"""Private setup check. Only a temporary SimMeter is used."""
import asyncio
import json
import os
from pathlib import Path
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def check(project, command, args):
    from pyflexlab.ai import Host
    from pyflexlab.equip_wrapper.simulated import SimMeter
    from pyomnix.mcp import compare_series, inspect_dataset, render_scientific_plot

    if not all(callable(fn) for fn in (compare_series, inspect_dataset, render_scientific_plot)):
        raise RuntimeError("Missing PyOmnix analysis functions")
    structured_only = "--structured-only" in args[-1].split()
    params = StdioServerParameters(command=command, args=args)
    async with stdio_client(params) as streams, ClientSession(*streams) as client:
        await client.initialize()
        names = {tool.name for tool in (await client.list_tools()).tools}
        kernel = {"start_kernel", "execute_cell", "close_kernel", "interrupt_kernel"}
        needed = {"connect_session", "capabilities", "heartbeat", "start_capture",
                  "capture_data", "stop", "end_session", "export_notebook"}
        if not needed <= names or names & kernel != (set() if structured_only else kernel):
            raise RuntimeError("Unexpected MCP tool set")
        before = await client.call_tool("capabilities", {})
        if not before.isError or "No grant attached" not in before.content[0].text:
            raise RuntimeError("MCP did not enforce explicit authorization")

        async def call(name, **arguments):
            result = await client.call_tool(name, arguments)
            if result.isError:
                raise RuntimeError(f"SimMeter check failed during {name}: {result.content[0].text}")
            data = json.loads(result.content[0].text)
            if data.get("ok") is False:
                raise RuntimeError(f"SimMeter rejected {name}: {data.get('error')}")
            return data

        meter = SimMeter()
        meter.setup(source_type="volt")
        meter.set_sense_model(lambda: meter.get_output_status()[0] / 1000)
        host = Host(project=project, instrument=meter)
        review = host.preview(dict(modes={"volt": dict(lower=0, upper=1, compliance=.002,
                                                       max_step=.1)}, min_interval_s=.001))
        session = host.authorize(review)
        try:
            await call("connect_session", session_file=str(session.file))
            if (await call("capabilities"))["limits"]["model"] != "SimMeter":
                raise RuntimeError("Unexpected instrument in setup check")
            await call("heartbeat")
            run = await call("begin", instrument="smu", request_id="setup-open")
            point = await call("source", run_id=run["id"], mode="volt", action="sample-at",
                               value=1., request_id="setup-point")
            await call("direct", run_id=run["id"], action="end", request_id="setup-close")
            notebook = Path((await call("export_notebook"))["path"])
            if point["reading"] != .001 or not notebook.is_file():
                raise RuntimeError("Unexpected simulated reading or missing notebook")
            await call("end_session")
            if not session.closed.wait(5) or session.status()["output"] != "off" or session.alerts:
                raise RuntimeError("Simulator shutdown not confirmed")
        finally:
            session.reclaim()
    return dict(tools=len(names), simulator="SimMeter", reading_A=point["reading"], output="off")


if __name__ == "__main__":
    # Keep even the simulated Host's database paths inside the temporary project.
    os.environ["PYLAB_LOCAL_SPECIFIC"] = os.environ["PYLAB_OUT_SPECIFIC"] = str(Path.cwd())
    report = asyncio.run(check(Path.cwd(), sys.argv[1], sys.argv[2:]))
    Path("result.json").write_text(json.dumps(report), encoding="utf-8")
