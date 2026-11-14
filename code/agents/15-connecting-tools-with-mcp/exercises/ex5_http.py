"""Exercise 5: the time of one call, in-process, over stdio and over HTTP; medians of 300
calls after 20 to warm up. MEASURED: digits change from run to run."""
import statistics
import sys
import time
from pathlib import Path

from lab.mcp_lite import HttpClient, HttpServer, Server, StdioClient
from lab.tools import ToolRegistry

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
from notes import notebook, tools  # noqa: E402


def median_us(call, n=300):
    for _ in range(20):
        call()
    times = []
    for _ in range(n):
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1e6


args = {"id": 7}
local = ToolRegistry(tools(notebook()))
print(f"in-process  {median_us(lambda: local.call('read_note', args)):9.1f} us")
with StdioClient([sys.executable, "server.py"], cwd=STEPS) as client:
    print(f"stdio       {median_us(lambda: client.call_tool('read_note', args)):9.1f} us")
server = Server(ToolRegistry(tools(notebook())), log=lambda text: None)
with HttpServer(server, port=33155) as http:
    client = HttpClient(http.url)
    print(f"HTTP        {median_us(lambda: client.call_tool('read_note', args)):9.1f} us")
