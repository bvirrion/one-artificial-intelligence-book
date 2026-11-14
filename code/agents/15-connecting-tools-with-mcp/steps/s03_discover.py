import sys
from pathlib import Path

from lab.mcp_lite import KEY, RpcError, StdioClient, request

with StdioClient([sys.executable, "server.py"], cwd=Path(__file__).parent) as client:
    found = client.discover()
    print("server:", found["_meta"][KEY + "serverInfo"])
    print("versions:", found["supportedVersions"])
    print("server capabilities:", found["capabilities"], "client's:", client.capabilities)

    bare = client.exchange(request(9, "tools/list", {}), timeout=5)  # no _meta at all
    print("no _meta ->", bare["error"]["code"], bare["error"]["message"])

    client.version = "2025-11-25"  # a client of the revision before
    try:
        client.list_tools()
    except RpcError as e:
        print("2025-11-25 ->", e.code, e.message)
        print("  data:", e.data)
        client.version = e.data["supported"][0]  # retry with a version both speak
    print(client.version, "->", [t["name"] for t in client.list_tools()])
