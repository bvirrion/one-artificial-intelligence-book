import sys
import traceback
from pathlib import Path

from lab.mcp_lite import RpcError, StdioClient

for flags in ([], ["--stderr"]):
    with StdioClient([sys.executable, "noisy_server.py", *flags],
                     cwd=Path(__file__).parent) as client:
        print("noisy_server.py", *flags)
        print("  tools:", [t["name"] for t in client.list_tools()])
        try:
            for i in (7, 8):
                text = client.call_tool("read_note", {"id": i})["content"][0]["text"]
                print("  read:", text)
        except RpcError as e:
            print(f"  the client died: RpcError: {e.code} {e.message}")
            print("    on the line:", e.data["line"])
            for f in traceback.extract_tb(e.__traceback__):
                print(f"    {Path(f.filename).name}, line {f.lineno}, in {f.name}")
    print("  the server's stderr:", client.log)
