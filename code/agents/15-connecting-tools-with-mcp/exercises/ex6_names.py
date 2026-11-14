"""Exercise 6: two servers with the same tools in one agent, and names the lab must rename."""
import sys
from pathlib import Path

from lab.mcp_lite import StdioClient, local_name, remote_tools
from lab.tools import ToolRegistry

STEPS = Path(__file__).resolve().parents[1] / "steps"
with StdioClient([sys.executable, "server.py"], cwd=STEPS) as a, \
        StdioClient([sys.executable, "server.py"], cwd=STEPS) as b:
    try:
        ToolRegistry(remote_tools(a) + remote_tools(b))
    except ValueError as e:
        print("two servers, no prefix ->", e)
    registry = ToolRegistry(remote_tools(a, prefix="lab_") + remote_tools(b, prefix="old_"))
    print("with prefixes ->", len(registry.tools), "tools:", registry.names()[:5], "...")
for names in (("read_note", "read-note"), ("Read.Note", "read_note"), ("notes.v1", "notes.v2")):
    print(names, "->", [local_name(n) for n in names])
