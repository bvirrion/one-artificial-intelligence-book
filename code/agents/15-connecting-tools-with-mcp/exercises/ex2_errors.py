"""Exercise 2: three ways a call fails, and what the model reads of each: refused by the
client's schema check, an error the tool reports, and a tool the server no longer has."""
import sys
from pathlib import Path

from lab.mcp_lite import StdioClient, remote_tools
from lab.tools import ToolRegistry

STEPS = Path(__file__).resolve().parents[1] / "steps"
with StdioClient([sys.executable, "server.py"], cwd=STEPS) as client:
    specs = client.list_tools()
    stale = [*specs, {**specs[1], "name": "drop_note", "description": "Delete a note."}]
    registry = ToolRegistry(remote_tools(client, specs=stale))  # one tool the server lacks
    for name, args in (("read_note", {"id": 0}), ("read_note", {"id": 99}),
                       ("drop_note", {"id": 3})):
        before = client.sent
        text = registry.call(name, args).text()
        print(f"{name} {args}: requests sent {client.sent - before}")
        print(f"  the model reads: {text}")
