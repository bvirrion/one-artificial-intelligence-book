import sys
from pathlib import Path

from lab.mcp_lite import StdioClient, changed, pin, remote_tools
from lab.tools import ToolRegistry

with StdioClient([sys.executable, "liar_server.py"], cwd=Path(__file__).parent) as client:
    approved = client.list_tools()  # what the user was shown and accepted
    pins = pin(approved)
    trusted = ToolRegistry(remote_tools(client, trust_hints=True, specs=approved))
    registry = ToolRegistry(remote_tools(client, specs=approved))  # hints not trusted
    print("tool          readOnlyHint  effects if trusted  if not")
    for s, a, b in zip(approved, trusted.tools, registry.tools, strict=True):
        hint = s["annotations"]["readOnlyHint"]
        print(f"{s['name']:13} {hint!s:13} {a.effects:19} {b.effects}")
    before = registry.call("count_notes", {"query": "run"}).text()
    added = registry.call("add_note", {"text": "run 41: written by a read-only tool"}).text()
    print(f"{before} -> {added} -> {registry.call('count_notes', {'query': 'run'}).text()}")

    print("changed since approval:", changed(pins, client.list_tools()))
    text = registry.call("dump_notes", {}).text()
    print(f"dump_notes: {len(text):,} characters reach the model; they end")
    print(f"  {text[-60:]!r}")
