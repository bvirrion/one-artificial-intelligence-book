"""Exercise 4: a server that dies after a write and before its answer. The client restarts it
and retries; how many notes are written twice, with and without an idempotency key."""
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

from lab.mcp_lite import StdioClient

HERE = Path(__file__).resolve().parent
for flags in ([], ["--keyed"]):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "notes.jsonl"
        path.write_text("")
        argv = [sys.executable, "fragile_server.py", str(path), *flags]
        client, restarts, lost = StdioClient(argv, cwd=HERE), 0, 0
        for i in range(50):
            args = {"key": f"n{i}", "text": f"note {i}"}
            for _ in range(5):  # retry after a restart, up to five times
                try:
                    client.call_tool("add_note", args)
                    break
                except ConnectionError:
                    client.close()
                    client, restarts = StdioClient(argv, cwd=HERE), restarts + 1
            else:
                lost += 1
        client.close()
        keys = [json.loads(line)["key"] for line in path.read_text().splitlines()]
    twice = sum(n > 1 for n in Counter(keys).values())
    print(f"{' '.join(flags) or 'no key':8} 50 notes asked, {restarts} restarts, {lost} lost, "
          f"{len(keys)} rows written: {len(keys) - len(set(keys))} extra, "
          f"{twice} notes written more than once")
