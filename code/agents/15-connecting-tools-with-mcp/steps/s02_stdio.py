import json
import sys
from pathlib import Path

from lab.mcp_lite import StdioClient, encode, meta, request

with StdioClient([sys.executable, "server.py"], cwd=Path(__file__).parent) as client:
    message = request(1, "server/discover", {"_meta": meta()})
    client.send(message)  # one line on the server's stdin
    reply = client.receive()  # one line from its stdout
    print(f"sent, one line of {len(encode(message).encode())} bytes:")
    print(json.dumps(message, indent=1))
    print(f"received, one line of {client.bytes_received} bytes:")
    print(json.dumps(reply, indent=1))
print("the server's stderr:", client.log, "exit code", client.proc.returncode)
