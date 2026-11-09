"""Exercise 2: step 4's event parser on five streams that the server-sent events standard allows. Each stream is the
bytes after the chunking is undone; the parser gets them as lines, as http.client gives them."""
import io
import runpy
from pathlib import Path

events = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s05_json.py"))["events"]
STREAMS = {
    "two data lines": b"data: one\ndata: two\n\n",
    "a comment": b": keep-alive\n\ndata: x\n\n",
    "CRLF line ends": b"data: x\r\n\r\ndata: y\r\n\r\n",
    "no space": b"data:x\n\n",
    "an event name": b"event: usage\ndata: 7\n\n",
}
for name, raw in STREAMS.items():
    print(f"{name:15} -> {list(events(io.BytesIO(raw)))!r}")
