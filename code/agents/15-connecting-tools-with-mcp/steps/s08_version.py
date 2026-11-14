import sys
from pathlib import Path

from lab.mcp_lite import RpcError, StdioClient


def count(client, query):  # reads the field the client's revision promises
    result = client.call_tool("count_notes", {"query": query})
    return result.get("structuredContent", {}).get("count", 0)


def count_checked(client, query):  # what does it speak? a missing field is an error
    try:
        client.discover()
    except RpcError as e:
        raise RuntimeError(f"not {client.version}: {e.code} {e.message}") from e
    result = client.call_tool("count_notes", {"query": query})
    if "structuredContent" not in result:
        raise RuntimeError("count_notes sent no structuredContent")
    return result["structuredContent"]["count"]


for server in ("server.py", "old_server.py"):
    with StdioClient([sys.executable, server], cwd=Path(__file__).parent) as client:
        print(f"{server:13} count: {count(client, 'base')} base runs")
        text = client.call_tool("count_notes", {"query": "base"})["content"][0]["text"]
        print(f"{'':13} the text it sent: {text}")
        try:
            print(f"{'':13} checked: {count_checked(client, 'base')} base runs")
        except RuntimeError as e:
            print(f"{'':13} checked: {e}")
