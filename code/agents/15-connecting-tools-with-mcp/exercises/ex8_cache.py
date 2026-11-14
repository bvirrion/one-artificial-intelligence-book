"""Exercise 8: a client that lists the tools before every call, against one that keeps the
list for its ttlMs: requests and bytes for the chapter's agent run."""
import sys
from pathlib import Path

from lab.agent import run_agent
from lab.mcp_lite import StdioClient, remote_tools
from lab.tools import ToolRegistry

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
from notes_agent import NotesAgent  # noqa: E402

task = "Which base run at learning rate 1e-3 has the lowest final loss?"
for relist in (True, False):
    with StdioClient([sys.executable, "server.py"], cwd=STEPS) as client:
        tools = remote_tools(client)
        if relist:  # check the list before each call, in case it changed
            for t in tools:
                fn = t.fn
                t.fn = lambda a, fn=fn: (client.list_tools(), fn(a))[1]
        tr = run_agent(NotesAgent(slip=0.3, seed=2), ToolRegistry(tools), task)
        ttl = client.request("tools/list")["ttlMs"]
    print(f"relist before each call {relist!s:5}: {client.sent - 1} requests, "
          f"{client.bytes_sent + client.bytes_received:,} bytes; {tr.final}")
print(f"the list says it stays fresh for {ttl:,} ms")
