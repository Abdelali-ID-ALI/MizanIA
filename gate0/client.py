import asyncio
import sys
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .store import Evidence, Record, RecordArgs, directory

OUTPUT = {"get_billing_record": Record, "reconcile_record": Evidence, "simulate_correction": Evidence}


@asynccontextmanager
async def stdio_session(module, environment, timeout=25):
    params = StdioServerParameters(command=sys.executable,args=["-m",module],env=environment)
    async with asyncio.timeout(timeout), stdio_client(params) as streams, ClientSession(*streams) as client:
        await client.initialize()
        yield client


def session():
    return stdio_session("gate0.server",{"MIZAN_DATA":str(directory())})


async def call(name, arguments):
    if name not in OUTPUT or set(arguments) != {"request"}:
        raise ValueError("Unknown tool or argument")
    request = RecordArgs.model_validate(arguments["request"])
    async with session() as client:
        result = await client.call_tool(name, {"request": request.model_dump()})
        if result.isError:
            raise ValueError(str(result.content))
        return OUTPUT[name].model_validate(result.structuredContent)
