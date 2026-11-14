"""Exercise 7: which Origin headers the HTTP server lets through."""
import sys
from pathlib import Path

from lab.mcp_lite import HttpClient, HttpServer, Server, request
from lab.tools import ToolRegistry

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from notes import notebook, tools  # noqa: E402

server = Server(ToolRegistry(tools(notebook())), log=lambda text: None)
with HttpServer(server, port=33157) as http:
    client = HttpClient(http.url)
    call = request(1, "tools/call", {"name": "read_note", "arguments": {"id": 7},
                                     "_meta": client.meta()})
    for origin in (None, "http://127.0.0.1:33157", "http://localhost:33157",
                   "http://localhost:8080", "https://pages.example", "http://rebind.example",
                   "null"):
        status, _ = client.post(call, {} if origin is None else {"Origin": origin})
        print(f"{origin!s:26} {status}")
