"""A server written for revision 2025-03-26, before structured tool output (2025-06-18):
no server/discover, no _meta read, text only, and no insisting on a handshake."""
from lab.mcp_lite import METHOD_NOT_FOUND, RpcError, Server
from lab.tools import ToolRegistry
from notes import notebook, tools


class OldServer(Server):
    def check(self, params):  # any version is welcome
        pass

    def dispatch(self, method, params):
        if method == "server/discover":
            raise RpcError(METHOD_NOT_FOUND, f"method not found: {method}")
        out = super().dispatch(method, params)
        return {k: v for k, v in out.items() if k not in ("resultType", "_meta")}


old = OldServer(ToolRegistry(tools(notebook())), name="old-notes",
                versions=("2025-03-26",))
old.serve_stdio()
