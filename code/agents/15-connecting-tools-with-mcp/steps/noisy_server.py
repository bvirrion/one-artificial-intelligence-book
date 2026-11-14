"""Chapter 15's server with one line added while debugging: it prints each read to
stdout, or to stderr when started with --stderr."""
import sys

from lab.mcp_lite import Server
from lab.tools import ToolRegistry
from notes import notebook, tools

registry = ToolRegistry(tools(notebook()))
read = registry.get("read_note").fn


def read_traced(args):
    out = sys.stderr if "--stderr" in sys.argv else sys.stdout
    print("debug: read_note", args, file=out)
    return read(args)


registry.get("read_note").fn = read_traced
Server(registry, name="lab-notes").serve_stdio()
