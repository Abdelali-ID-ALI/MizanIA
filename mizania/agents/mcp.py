"""Read-only scoped MCP service. The operator, never the model, sets the scope."""
import asyncio
import os
from pathlib import Path
from contextlib import asynccontextmanager

from mcp.server.fastmcp import FastMCP
from mcp.shared.exceptions import McpError

from gate0.client import stdio_session
from mizania.data import connect

from .contracts import Proof, Scope, ToolArgs
from .domain import inspect, simulation

TOOLS = {
    "reconcile_chain": ("Compare reference and observed lineage, tariffs, quotas, quantities and postings for the incident.","controls"),
    "inspect_logs": ("Read processing journals for the incident.","journals"),
    "inspect_schema": ("Read the pipeline schema and units.","schema"),
    "quantify_impact": ("Measure due-date and current losses and overcharges in integer cents.","impact"),
    "simulate_repair": ("Simulate and verify a business correction on an isolated copy; return before/after.","simulation"),
}


def evidence(kind):
    scope=Scope.model_validate_json(os.environ["MIZAN_SCOPE"])
    with connect(Path(os.environ["MIZAN_OPS"])) as db:
        return simulation(db,scope) if kind=="simulation" else inspect(db,scope,kind)


def bind_tools(server):
    for name,(description,kind) in TOOLS.items():
        def install(kind):
            def tool() -> Proof:
                return evidence(kind)
            return tool
        server.tool(name=name,description=description)(install(kind))


class BoundedServer(FastMCP):
    async def call_tool(self,name,arguments):
        if name not in TOOLS:
            raise ValueError("Unknown evidence tool")
        ToolArgs.model_validate(arguments)
        return await super().call_tool(name,arguments)


@asynccontextmanager
async def scoped_session(path,scope,timeout):
    async with stdio_session("mizania.agents.mcp",{"MIZAN_OPS":str(path.resolve()),
                            "MIZAN_SCOPE":scope.model_dump_json()},timeout=timeout) as client:
        yield client


def call(path,scope,name,args,timeout=25):
    if name not in TOOLS:
        raise ValueError("Unknown evidence tool")
    ToolArgs.model_validate(args)
    async def request():
        async with scoped_session(path,scope,timeout) as client:
            result=await client.call_tool(name,{})
            if result.isError:
                raise ValueError(str(result.content)[:400])
            proof=Proof.model_validate(result.structuredContent)
            if proof.kind!=TOOLS[name][1]:
                raise ValueError("Unexpected evidence kind")
            return proof
    try:
        return asyncio.run(request())
    except (McpError,ExceptionGroup) as exc:
        raise RuntimeError(f"MCP stdio {name}: {exc}") from exc


if __name__=="__main__":
    server=BoundedServer("MizanIA telecom evidence")
    bind_tools(server)
    server.run(transport="stdio")
