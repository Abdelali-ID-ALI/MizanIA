from mcp.server.fastmcp import FastMCP

from .store import Evidence, Record, RecordArgs, evidence

class BillingServer(FastMCP):
    async def call_tool(self, name, arguments):
        if name not in {"get_billing_record", "reconcile_record", "simulate_correction"}:
            raise ValueError("Unknown billing tool")
        if set(arguments) != {"request"}:
            raise ValueError("Expected exactly one request")
        RecordArgs.model_validate(arguments["request"])
        return await super().call_tool(name, arguments)


server = BillingServer("MizanIA fixture")


@server.tool()
def get_billing_record(request: RecordArgs) -> Record:
    """Read a billing record by its positive integer ID."""
    return Record(**evidence(request.record_id).model_dump(exclude={"delta"}))


@server.tool()
def reconcile_record(request: RecordArgs) -> Evidence:
    """Compare a billed amount to rated usage and return the signed difference in cents."""
    return evidence(request.record_id)


@server.tool()
def simulate_correction(request: RecordArgs) -> Evidence:
    """Preview a proposed correction without changing the billing record."""
    return evidence(request.record_id)


if __name__ == "__main__":
    server.run(transport="stdio")
