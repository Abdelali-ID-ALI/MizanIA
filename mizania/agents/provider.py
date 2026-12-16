"""Provider contract for one bounded model decision."""
import json
import os
import time
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlsplit

import httpx
from langchain_ollama import ChatOllama
from ollama import ResponseError
from pydantic import Field, model_validator

from gate0.llm import MODEL, URL, measured

from .contracts import Strict


class ProviderSettings(Strict):
    provider: str = "ollama"
    model: str = MODEL
    endpoint: str = URL
    temperature: float = Field(default=0.0, ge=0, le=2)
    seed: int = 7
    context: int = Field(default=4096, ge=1024, le=4096)
    threads: int = Field(default=2, ge=1, le=2)
    timeout: float = Field(default=55.0, gt=0, le=55)
    output_limit: int = Field(default=768, ge=1, le=1024)
    tool_calling: bool = True
    structured_outputs: bool = True
    api_key_env: str | None = Field(default=None, pattern=r"^[A-Z_][A-Z0-9_]*$")
    allow_external: bool = False
    top_p: float | None = Field(default=None, gt=0, le=1)

    @model_validator(mode="after")
    def validate_endpoint(self):
        if self.provider not in {"ollama", "openai_compatible"}:
            return self
        endpoint = urlsplit(self.endpoint)
        loopback = endpoint.hostname in {"127.0.0.1", "::1", "localhost"}
        if (not endpoint.hostname or endpoint.username or endpoint.password
            or endpoint.query or endpoint.fragment):
            raise ValueError("Use a base URL without embedded credentials, query or fragment")
        if self.provider == "ollama":
            if endpoint.scheme != "http" or not loopback:
                raise ValueError("Local Ollama requires a loopback HTTP endpoint")
        if self.provider == "openai_compatible":
            if not ((loopback and endpoint.scheme in {"http", "https"})
                    or (self.allow_external and endpoint.scheme == "https")):
                raise ValueError("OpenAI-compatible endpoints require loopback or an explicitly enabled HTTPS URL")
        return self


@dataclass
class Reply:
    content: str
    tool_calls: list[dict]
    invalid_tool_calls: list[dict]
    metrics: dict


class ProviderError(RuntimeError):
    pass


class DecisionProvider(Protocol):
    settings: ProviderSettings

    def decide(self, prompt: str, *, timeout: float, max_tokens: int,
               schema: dict | None, tools: list[dict]) -> Reply: ...


class LocalOllama:
    def __init__(self, settings: ProviderSettings):
        if settings.provider != "ollama":
            raise ValueError(f"No configured adapter for provider {settings.provider!r}")
        self.settings = settings

    def decide(self, prompt, *, timeout, max_tokens, schema, tools):
        s = self.settings
        runnable = ChatOllama(model=s.model, base_url=s.endpoint, num_ctx=s.context,
                              num_thread=s.threads, num_gpu=0, temperature=s.temperature,
                              reasoning=False, seed=s.seed, num_predict=max_tokens,
                              keep_alive="10m", top_p=s.top_p,
                              client_kwargs={"timeout": timeout, "trust_env": False})
        runnable = runnable.bind(format=schema) if schema else runnable.bind_tools(tools)
        try:
            message, metrics = measured(runnable.bind(stream=False), prompt)
        except (httpx.HTTPError, ResponseError) as exc:
            raise ProviderError(f"{type(exc).__name__}: {exc}") from exc
        return Reply(message.content, message.tool_calls, message.invalid_tool_calls, metrics)


class OpenAICompatible:
    """Non-streaming Chat Completions with locally validated decisions."""

    def __init__(self, settings: ProviderSettings, *, transport: httpx.BaseTransport | None=None):
        if settings.provider != "openai_compatible":
            raise ValueError("Expected openai_compatible provider settings")
        self.settings = settings
        self.transport = transport

    def decide(self, prompt, *, timeout, max_tokens, schema, tools):
        s = self.settings
        headers = {}
        if s.api_key_env:
            key = os.environ.get(s.api_key_env)
            if not key:
                raise ProviderError(f"Missing API key environment variable {s.api_key_env}")
            headers["Authorization"] = f"Bearer {key}"
        payload = {"model":s.model,"messages":[{"role":"user","content":prompt}],
                   "stream":False,"temperature":s.temperature,"seed":s.seed,
                   "max_completion_tokens":max_tokens}
        if s.top_p is not None:
            payload["top_p"] = s.top_p
        if schema and not tools and s.structured_outputs:
            payload["response_format"] = {"type":"json_schema","json_schema":{"name":"decision","schema":schema}}
        elif tools and not schema and s.tool_calling:
            payload.update(tools=tools,tool_choice="required",parallel_tool_calls=False)
        else:
            raise ProviderError("Provider does not support the requested decision mode")
        start = time.monotonic()
        try:
            with httpx.Client(timeout=min(timeout,s.timeout),trust_env=False,transport=self.transport) as client:
                response = client.post(s.endpoint.rstrip("/")+"/chat/completions",json=payload,headers=headers)
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as exc:
            raise ProviderError(f"Chat Completions returned HTTP {exc.response.status_code}") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise ProviderError(f"Chat Completions request failed ({type(exc).__name__})") from exc
        try:
            choice, = data["choices"]
            message = choice["message"]
            usage = data["usage"]
            prompt_tokens, completion_tokens = usage["prompt_tokens"], usage["completion_tokens"]
            if any(type(count) is not int or count<0 for count in (prompt_tokens,completion_tokens)):
                raise ValueError("Invalid token counts")
            content = message.get("content")
            if content is not None and not isinstance(content,str):
                raise ValueError("Invalid message content")
            raw_calls = message.get("tool_calls",[])
            if not isinstance(raw_calls,list):
                raise ValueError("Invalid tool calls")
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ProviderError("Invalid Chat Completions response or missing token usage") from exc
        if message.get("refusal") or choice.get("finish_reason") in {"length","content_filter"}:
            raise ProviderError("Chat Completions returned a refusal or incomplete decision")
        if prompt_tokens+completion_tokens>s.context or completion_tokens>max_tokens:
            raise ProviderError("Chat Completions exceeded the configured token limits")
        calls, invalid = [], []
        for call in raw_calls:
            try:
                fn = call["function"]
                args = json.loads(fn["arguments"])
                if call.get("type")!="function" or not isinstance(args,dict) or not isinstance(fn["name"],str):
                    raise ValueError("Invalid function call")
                calls.append({"name":fn["name"],"args":args})
            except (ValueError, TypeError, KeyError, AttributeError):
                invalid.append({"error":"Invalid function call"})
        metrics = {"prompt_eval_count":prompt_tokens,"eval_count":completion_tokens,
                   "done_reason":choice.get("finish_reason"),"seconds":round(time.monotonic()-start,3)}
        return Reply(content or "",calls,invalid,metrics)


def create_provider(settings: ProviderSettings) -> DecisionProvider:
    adapters = {"ollama":LocalOllama,"openai_compatible":OpenAICompatible}
    if settings.provider not in adapters:
        raise ValueError(f"No configured adapter for provider {settings.provider!r}")
    return adapters[settings.provider](settings)


default_provider = create_provider(ProviderSettings())
