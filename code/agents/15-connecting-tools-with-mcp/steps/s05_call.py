import sys
from pathlib import Path

from lab.agent import run_agent
from lab.mcp_lite import StdioClient, remote_tools
from lab.tools import ToolRegistry
from notes_agent import NotesAgent

task = "Which base run at learning rate 1e-3 has the lowest final loss?"
agent = NotesAgent(slip=0.3, seed=2)
print(agent.describe())
with StdioClient([sys.executable, "server.py"], cwd=Path(__file__).parent) as client:
    tr = run_agent(agent, ToolRegistry(remote_tools(client)), task, max_steps=12)
for m in tr.messages[1:]:
    print(f"  {m['role']:11} {m['content'][:70]}")
print(f"{tr.stop}; {len(tr.calls())} calls, {client.sent} MCP requests, "
      f"{client.bytes_sent + client.bytes_received:,} bytes on the pipe")
