"""Weekend problem: what a stdio server costs the agent. Part I counts the messages of the
chapter's run (exact); Parts II-IV time calls and start-ups (MEASURED: digits change)."""
import statistics
import sys
import time
from pathlib import Path

from lab.agent import run_agent
from lab.mcp_lite import StdioClient, remote_tools
from lab.tools import ToolRegistry

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
from notes import notebook, tools  # noqa: E402
from notes_agent import NotesAgent  # noqa: E402

TASK = "Which base run at learning rate 1e-3 has the lowest final loss?"


def timed(call, n, warm=20):
    for _ in range(warm):
        call()
    out = []
    for _ in range(n):
        start = time.perf_counter()
        call()
        out.append(time.perf_counter() - start)
    return statistics.median(out), statistics.quantiles(out, n=10)[-1]


print("Part I: the chapter's run over stdio")
with StdioClient([sys.executable, "server.py"], cwd=STEPS) as client:
    client.discover()
    tr = run_agent(NotesAgent(slip=0.3, seed=2), ToolRegistry(remote_tools(client)), TASK)
    print(f"  {client.sent} requests, {client.received} responses, {len(tr.calls())} tool calls;"
          f" {client.bytes_sent:,} bytes out, {client.bytes_received:,} back; {tr.final}")

print("Part II: one call of read_note, median and 90th percentile of 1,000")
local = ToolRegistry(tools(notebook()))
m, p = timed(lambda: local.call("read_note", {"id": 7}), 1000)
print(f"  in-process {m * 1e6:8.1f} us  p90 {p * 1e6:8.1f} us")
with StdioClient([sys.executable, "server.py"], cwd=STEPS) as client:
    m, p = timed(lambda: client.call_tool("read_note", {"id": 7}), 1000)
    print(f"  stdio      {m * 1e6:8.1f} us  p90 {p * 1e6:8.1f} us")

    print("Part III: the whole run, in-process and over stdio, median of 20")
    for name, registry in (("in-process", ToolRegistry(tools(notebook()))),
                           ("stdio", ToolRegistry(remote_tools(client)))):
        m, _ = timed(lambda r=registry: run_agent(NotesAgent(slip=0.3, seed=2), r, TASK), 20, 2)
        print(f"  {name:10} {m * 1e3:8.2f} ms")


def start():
    with StdioClient([sys.executable, "server.py"], cwd=STEPS) as c:
        c.discover()


print("Part IV: start a server and get its first answer, median of 10")
m, _ = timed(start, 10, 1)
print(f"  {m * 1e3:8.1f} ms")
