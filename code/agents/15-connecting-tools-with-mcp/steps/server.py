"""Chapter 15's MCP server: the notebook's tools, one JSON message a line on stdin, stdout."""
from lab.mcp_lite import Server
from lab.tools import ToolRegistry
from notes import COUNT, notebook, tools

server = Server(ToolRegistry(tools(notebook())), name="lab-notes",
                instructions="Training runs: search, read, count and add notes.",
                outputs={"count_notes": COUNT})
server.log("lab-notes: ready on stdin")  # to stderr: stdout carries only messages
server.serve_stdio()
