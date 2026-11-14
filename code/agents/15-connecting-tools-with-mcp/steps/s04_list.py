import json
import sys
from pathlib import Path

from lab.agent import count_tokens
from lab.mcp_lite import StdioClient, remote_tools
from lab.tools import ToolRegistry

with StdioClient([sys.executable, "server.py"], cwd=Path(__file__).parent) as client:
    specs = client.list_tools()
    for s in specs:
        hints, out = s["annotations"], "outputSchema" in s
        print(f"{s['name']:13} hints {hints}  output schema: {out}")
    registry = ToolRegistry(remote_tools(client, specs=specs))  # Tools that call the server
    shown = registry.schemas()[1]
    print(shown["name"], repr(shown["description"]), shown["input_schema"]["properties"])
    print("the four schemas:", count_tokens(json.dumps(registry.schemas())), "tokens;",
          "effects", [t.effects for t in registry.tools])
    print(registry.call("count_notes", {"query": "base"}).text())
    print(registry.call("read_note", {"id": "7"}).text())  # refused here, never sent
    print(f"{client.sent} requests, {client.bytes_sent:,} bytes out, "
          f"{client.bytes_received:,} bytes back")
