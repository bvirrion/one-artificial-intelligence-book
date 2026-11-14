"""Exercise 4's server: add_note appends to a file, then, one time in five, dies before it
answers. argv: the file, and --keyed to make add_note skip a key already written."""
import json
import os
import random
import sys

from lab.mcp_lite import Server
from lab.tools import Tool, ToolRegistry

path, keyed = sys.argv[1], "--keyed" in sys.argv


def add_note(a):
    with open(path, encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    tries = sum(r["key"] == a["key"] for r in rows)  # how often this note was written
    if keyed and tries:
        return f"note {a['key']} was already added"
    with open(path, "a", encoding="utf8") as f:
        f.write(json.dumps(a) + "\n")
    if random.Random(f"{a['key']}:{tries}").random() < 0.2:
        os._exit(1)  # the write happened; the answer never leaves
    return f"note {a['key']} added"


schema = {"type": "object", "properties": {"key": {"type": "string"}, "text": {"type": "string"}},
          "required": ["key", "text"]}
Server(ToolRegistry([Tool("add_note", "Add a note.", schema, add_note, "write")]),
       log=lambda text: None).serve_stdio()
