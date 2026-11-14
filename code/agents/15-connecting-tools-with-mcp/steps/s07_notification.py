import sys
from pathlib import Path

from lab.mcp_lite import StdioClient, meta, notification, request


def ask(client, message, timeout=2.0):  # send, wait for the answer: for requests only
    client.send(message)
    return client.receive(timeout)


with StdioClient([sys.executable, "server.py"], cwd=Path(__file__).parent) as client:
    reply = ask(client, request(1, "tools/list", {"_meta": meta()}))
    print("request ->", len(reply["result"]["tools"]), "tools")
    try:
        ask(client, notification("notifications/cancelled", {"requestId": 1}))
    except TimeoutError as e:
        print("notification -> TimeoutError:", e)
    client.notify("notifications/cancelled", {"requestId": 1})  # send it and go on
    print("notify, then a request ->", len(client.list_tools()), "tools")
print("the server's stderr:", *client.log, sep="\n  ")
