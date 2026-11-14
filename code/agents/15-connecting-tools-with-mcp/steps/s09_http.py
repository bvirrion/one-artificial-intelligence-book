from lab.mcp_lite import HttpClient, HttpServer, Server, request
from lab.tools import ToolRegistry
from notes import COUNT, notebook, tools

server = Server(ToolRegistry(tools(notebook())), name="lab-notes",
                outputs={"count_notes": COUNT}, log=lambda text: None)
with HttpServer(server, port=33150) as http:  # bound to 127.0.0.1 only
    client = HttpClient(http.url)
    print(http.url, "->", client.discover()["supportedVersions"])
    call = request(9, "tools/call", {"name": "read_note", "arguments": {"id": 7},
                                     "_meta": client.meta()})
    print("a POST of tools/call carries:")
    for name, value in client.headers(call).items():
        print(f"  {name}: {value}")

    for label, headers in (("as computed", {}),
                           ("Mcp-Name: add_note", {"Mcp-Name": "add_note"}),
                           ("from a web page", {"Origin": "https://pages.example"})):
        status, body = client.post(call, headers)
        said = (body["result"]["content"][0]["text"] if "result" in body
                else f"{body['error']['code']} {body['error']['message']}")
        print(f"{label:19} {status} {said}")
    status, body = client.post(request(10, "tools/delete", {"_meta": client.meta()}))
    print(f"{'tools/delete':19} {status} {body['error']['code']} {body['error']['message']}")
    print(f"{'a notification':19} {client.notify('notifications/cancelled')}, no body")
