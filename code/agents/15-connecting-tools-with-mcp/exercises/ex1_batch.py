"""Exercise 1: a JSON-RPC batch, two requests in one array, sent to the chapter's server."""
import sys
from pathlib import Path

from lab.mcp_lite import StdioClient, meta, request

STEPS = Path(__file__).resolve().parents[1] / "steps"
with StdioClient([sys.executable, "server.py"], cwd=STEPS) as client:
    batch = [request(1, "tools/list", {"_meta": meta()}),
             request(2, "tools/call", {"name": "read_note", "arguments": {"id": 7},
                                       "_meta": meta()})]
    client.send(batch)
    print("batch ->", client.receive())
    for message in batch:
        client.send(message)
        reply = client.receive()
        print(f"alone, id {message['id']} ->", "result" if "result" in reply else reply["error"])
