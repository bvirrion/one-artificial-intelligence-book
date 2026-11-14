"""A small Model Context Protocol, both ends, with no library (Book 16 ch. 15).

MCP is JSON-RPC 2.0 messages carried over a transport. This module follows the revision
current at writing, 2026-07-28, which is stateless: there is no handshake, and every request
carries in params._meta the protocol version it speaks and the client's capabilities. It
implements what chapter 15 needs: server/discover, tools/list and tools/call, over stdio
(one JSON message a line on a subprocess's stdin and stdout, logs on stderr) and over HTTP
(one POST endpoint bound to 127.0.0.1, answered with a single application/json body). Not
here: resources, prompts, subscriptions, input_required results, server-sent events,
authorization.

Server(registry) serves a lab.tools.ToolRegistry: handle(message) answers one message and
never raises; serve_stdio() loops over stdin; HttpServer(server, port) puts it behind HTTP.
StdioClient(argv) starts a server as a subprocess; HttpClient(url) talks to an HttpServer.
Both add the _meta to every request, count the messages and bytes they send and receive, and
raise RpcError for an error response, TimeoutError when no answer comes in time.
remote_tools(client) turns the server's tools into lab.tools Tools an agent can register:
the other party's descriptions and results cross into the agent here, so it is where the
host checks.
"""
import hashlib
import itertools
import json
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from lab.tools import Tool, ToolError, ToolResult

VERSION = "2026-07-28"
KEY = "io.modelcontextprotocol/"
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND = -32700, -32600, -32601
INVALID_PARAMS, INTERNAL_ERROR = -32602, -32603
HEADER_MISMATCH, MISSING_CAPABILITY, UNSUPPORTED_VERSION = -32020, -32021, -32022
METHODS = ("server/discover", "tools/list", "tools/call")
STATUS = {PARSE_ERROR: 400, INVALID_REQUEST: 400, INVALID_PARAMS: 400, HEADER_MISMATCH: 400,
          MISSING_CAPABILITY: 400, UNSUPPORTED_VERSION: 400, METHOD_NOT_FOUND: 404,
          INTERNAL_ERROR: 500}


class RpcError(Exception):
    """An error response, or a message that could not be read."""

    def __init__(self, code: int, message: str, data=None):
        super().__init__(f"{code} {message}")
        self.code, self.message, self.data = code, message, data


def request(id, method: str, params: dict | None = None) -> dict:
    message = {"jsonrpc": "2.0", "id": id, "method": method}
    if params is not None:
        message["params"] = params
    return message


def notification(method: str, params: dict | None = None) -> dict:
    """A request with no id: the receiver must not answer it."""
    message = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        message["params"] = params
    return message


def result(id, value: dict) -> dict:
    return {"jsonrpc": "2.0", "id": id, "result": value}


def error(id, code: int, message: str, data=None) -> dict:
    body = {"code": code, "message": message}
    if data is not None:
        body["data"] = data
    return {"jsonrpc": "2.0", "id": id, "error": body}


def encode(message: dict) -> str:
    """One line: compact JSON, whose strings escape any newline, and a newline to end it."""
    return json.dumps(message, separators=(",", ":"), ensure_ascii=False) + "\n"


def decode(line: str) -> dict:
    """The message on one line; RpcError(PARSE_ERROR) with the parser's own words if it is not
    JSON, and the start of the line in its data."""
    try:
        return json.loads(line)
    except json.JSONDecodeError as e:
        raise RpcError(PARSE_ERROR, f"parse error at column {e.colno}: {e.msg}",
                       {"line": line.strip()[:60]}) from e


def meta(version: str = VERSION, capabilities: dict | None = None, info: dict | None = None):
    """The _meta every request carries in this revision."""
    out = {KEY + "protocolVersion": version, KEY + "clientCapabilities": capabilities or {}}
    if info is not None:
        out[KEY + "clientInfo"] = info
    return out


def unnumbered(code: int, message: str) -> dict:
    """An error response with no id, as HTTP sends for a refused notification or origin."""
    body = error(None, code, message)
    del body["id"]
    return body


class Server:
    """A ToolRegistry served over MCP. outputs: {tool name: output schema}; such a tool
    returns JSON text, sent both as text and as structuredContent."""

    def __init__(self, registry, name: str = "lab-tools", version: str = "1.0",
                 instructions: str = "", versions=(VERSION,), outputs: dict | None = None,
                 log=None):
        self.registry, self.name, self.version = registry, name, version
        self.instructions, self.versions = instructions, tuple(versions)
        self.outputs = outputs or {}
        self.log = log or (lambda text: print(text, file=sys.stderr, flush=True))

    def info(self) -> dict:
        return {"name": self.name, "version": self.version}

    def handle(self, message) -> dict | None:
        """The response to one message, or None for a notification. Never raises."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" \
                or not isinstance(message.get("method"), str):
            id = message.get("id") if isinstance(message, dict) else None
            return error(id, INVALID_REQUEST, "not a JSON-RPC 2.0 request")
        if "id" not in message:
            self.log(f"notification {message['method']}: no response")
            return None
        id = message["id"]
        if isinstance(id, bool) or not isinstance(id, (str, int)):
            return error(None, INVALID_REQUEST, "id must be a string or an integer")
        try:
            return result(id, self.dispatch(message["method"], message.get("params", {})))
        except RpcError as e:
            return error(id, e.code, e.message, e.data)
        except Exception as e:  # noqa: BLE001  the server answers, and logs what went wrong
            self.log(f"{message['method']} failed: {type(e).__name__}: {e}")
            return error(id, INTERNAL_ERROR, "internal error")

    def check(self, params: dict) -> None:
        """The per-request metadata: the version must be one this server speaks."""
        m = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
        version = m.get(KEY + "protocolVersion")
        if version is None:
            raise RpcError(INVALID_PARAMS, f"missing _meta {KEY}protocolVersion")
        if version not in self.versions:
            raise RpcError(UNSUPPORTED_VERSION, f"unsupported protocol version {version}",
                           {"supported": list(self.versions), "requested": version})
        if not isinstance(m.get(KEY + "clientCapabilities"), dict):
            raise RpcError(INVALID_PARAMS, f"missing _meta {KEY}clientCapabilities")

    def dispatch(self, method: str, params) -> dict:
        if method not in METHODS:
            raise RpcError(METHOD_NOT_FOUND, f"method not found: {method}")
        if not isinstance(params, dict):
            raise RpcError(INVALID_PARAMS, "params must be an object")
        self.check(params)
        ours = {"_meta": {KEY + "serverInfo": self.info()}}
        if method == "server/discover":
            return {"resultType": "complete", "supportedVersions": list(self.versions),
                    "capabilities": {"tools": {}}, "instructions": self.instructions, **ours}
        if method == "tools/list":
            return {"resultType": "complete", "tools": self.tool_list(), "ttlMs": 60_000,
                    "cacheScope": "private", **ours}
        return {**self.call_tool(params), **ours}

    def tool_list(self) -> list[dict]:
        out = []
        for t in self.registry.tools:  # always in the registry's order
            spec = {"name": t.name, "description": t.description, "inputSchema": t.schema,
                    "annotations": {"readOnlyHint": t.effects == "read",
                                    "openWorldHint": t.effects == "external"}}
            if t.name in self.outputs:
                spec["outputSchema"] = self.outputs[t.name]
            out.append(spec)
        return out

    def call_tool(self, params: dict) -> dict:
        name, args = params.get("name"), params.get("arguments", {})
        if not isinstance(name, str) or self.registry.get(name) is None:
            raise RpcError(INVALID_PARAMS, f"unknown tool: {name}")
        if not isinstance(args, dict):
            raise RpcError(INVALID_PARAMS, "arguments must be an object")
        r = self.registry.call(name, args)
        text = r.content if r.ok else r.error.removeprefix(f"{name}: ")
        out = {"resultType": "complete", "isError": not r.ok,
               "content": [{"type": "text", "text": text}]}
        if r.ok and name in self.outputs:
            out["structuredContent"] = json.loads(r.content)
        return out

    def serve_stdio(self, stdin=None, stdout=None) -> None:
        """Answer one message a line until stdin closes. Only messages go to stdout."""
        stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
        for line in iter(stdin.readline, ""):
            if not line.strip():
                continue
            try:
                reply = self.handle(decode(line))
            except RpcError as e:
                reply = error(None, e.code, e.message)
            if reply is not None:
                stdout.write(encode(reply))
                stdout.flush()


class Client:
    """What both transports share: ids, _meta, counts, and the three methods."""

    def __init__(self, timeout: float = 5.0, version: str = VERSION,
                 capabilities: dict | None = None, info: dict | None = None):
        self.timeout, self.version = timeout, version
        self.capabilities = capabilities or {}
        self.info = info or {"name": "lab-agent", "version": "1.0"}
        self.ids = itertools.count(1)
        self.sent = self.received = self.bytes_sent = self.bytes_received = 0

    def meta(self) -> dict:
        return meta(self.version, self.capabilities, self.info)

    def request(self, method: str, params: dict | None = None, timeout=None) -> dict:
        """Send a request with this client's _meta; the result, or RpcError."""
        params = dict(params or {})
        params["_meta"] = {**self.meta(), **params.get("_meta", {})}
        reply = self.exchange(request(next(self.ids), method, params),
                              self.timeout if timeout is None else timeout)
        if "error" in reply:
            e = reply["error"]
            raise RpcError(e.get("code", INTERNAL_ERROR), e.get("message", ""), e.get("data"))
        return reply["result"]

    def discover(self) -> dict:
        return self.request("server/discover")

    def list_tools(self) -> list[dict]:
        return self.request("tools/list")["tools"]

    def call_tool(self, name: str, arguments: dict) -> dict:
        return self.request("tools/call", {"name": name, "arguments": arguments})

    def exchange(self, message: dict, timeout: float) -> dict:
        raise NotImplementedError


class StdioClient(Client):
    """A server started as a subprocess; messages on its stdin and stdout, its log in .log."""

    def __init__(self, argv: list[str], cwd=None, env=None, **kw):
        super().__init__(**kw)
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, encoding="utf8",
                                     bufsize=1, cwd=cwd, env=env)
        self.lines, self.log, self.pumps = queue.Queue(), [], []
        for stream, put in ((self.proc.stdout, self.lines.put),
                            (self.proc.stderr, lambda s: self.log.append(s.rstrip("\n")))):
            self.pumps.append(threading.Thread(target=self._pump, args=(stream, put),
                                               daemon=True))
            self.pumps[-1].start()

    def _pump(self, stream, put) -> None:
        for line in iter(stream.readline, ""):
            put(line)
        if stream is self.proc.stdout:
            put(None)  # the end of the messages

    def send(self, message: dict) -> None:
        line = encode(message)
        self.proc.stdin.write(line)
        self.proc.stdin.flush()
        self.sent += 1
        self.bytes_sent += len(line.encode())

    def notify(self, method: str, params: dict | None = None) -> None:
        self.send(notification(method, params))

    def receive(self, timeout: float | None = None) -> dict:
        """The next message from the server; TimeoutError if none comes within timeout."""
        wait = self.timeout if timeout is None else timeout
        try:
            line = self.lines.get(timeout=wait)
        except queue.Empty:
            raise TimeoutError(f"no message from the server within {wait} s") from None
        if line is None:
            raise ConnectionError("the server closed its standard output")
        self.received += 1
        self.bytes_received += len(line.encode())
        return decode(line)

    def exchange(self, message: dict, timeout: float) -> dict:
        self.send(message)
        end = time.monotonic() + timeout
        while True:  # a reply carries the id of its request
            reply = self.receive(max(0.0, end - time.monotonic()))
            if reply.get("id") == message["id"]:
                return reply

    def close(self, wait: float = 2.0) -> int:
        """Close stdin, wait for the server to exit, then terminate it, then kill it; read the
        rest of its stderr into .log; its exit code."""
        try:
            self.proc.stdin.close()
            code = self.proc.wait(wait)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                code = self.proc.wait(wait)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                code = self.proc.wait()
        for pump in self.pumps:
            pump.join(wait)
        return code

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # the server's log, not the console's
        pass

    def reply(self, status: int, body: dict | None = None) -> None:
        data = b"" if body is None else encode(body).encode()
        self.send_response(status)
        if body is not None:
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # this revision has no GET stream
        self.reply(405)

    def do_POST(self):
        http = self.server.owner
        origin = self.headers.get("Origin")
        if origin is not None and origin not in http.origins:
            refused = unnumbered(INVALID_REQUEST, f"origin not allowed: {origin}")
            return self.reply(403, refused)
        try:
            message = decode(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        except RpcError as e:
            return self.reply(400, error(None, e.code, e.message))
        if isinstance(message, dict) and "id" not in message:
            refused = http.server.handle(message)
            if refused is None:
                return self.reply(202)
            return self.reply(400, unnumbered(refused["error"]["code"],
                                              refused["error"]["message"]))
        problem = http.headers_problem(self.headers, message)
        if problem:
            id = message.get("id") if isinstance(message, dict) else None
            return self.reply(400, error(id, HEADER_MISMATCH, problem))
        reply = http.server.handle(message)
        code = reply.get("error", {}).get("code")
        self.reply(STATUS.get(code, 200), reply)


class HttpServer:
    """A Server behind one POST endpoint on 127.0.0.1, in a thread. origins: those allowed
    when a request carries an Origin header (a browser's); None allows this server's own."""

    def __init__(self, server: Server, port: int, origins=None):
        self.server, self.port = server, port
        self.origins = set(origins) if origins is not None else {
            f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
        self.httpd.owner = self
        self.url = f"http://127.0.0.1:{port}/mcp"

    @staticmethod
    def headers_problem(headers, message) -> str:
        """Why the mirrored headers do not match the body, or ''."""
        if not isinstance(message, dict):
            return ""
        params = message.get("params") if isinstance(message.get("params"), dict) else {}
        m = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
        want = {"MCP-Protocol-Version": m.get(KEY + "protocolVersion"),
                "Mcp-Method": message.get("method")}
        if message.get("method") == "tools/call":
            want["Mcp-Name"] = params.get("name")
        for name, body in want.items():
            if headers.get(name) is None:
                return f"Header mismatch: missing {name}"
            if headers.get(name) != str(body):
                return f"Header mismatch: {name} {headers.get(name)!r} but body {body!r}"
        return ""

    def start(self) -> "HttpServer":
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()


class HttpClient(Client):
    """Each message its own POST, with the headers that mirror the body."""

    def __init__(self, url: str, **kw):
        super().__init__(**kw)
        self.url = url
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def headers(self, message: dict) -> dict:
        out = {"Content-Type": "application/json",
               "Accept": "application/json, text/event-stream"}
        if "id" in message:
            params = message.get("params", {})
            version = params.get("_meta", {}).get(KEY + "protocolVersion", "")
            out["MCP-Protocol-Version"] = version
            out["Mcp-Method"] = message["method"]
            if message["method"] == "tools/call":
                out["Mcp-Name"] = params.get("name", "")
        return out

    def post(self, message: dict, headers: dict | None = None, timeout=None):
        """(HTTP status, the decoded body or None): headers replace the computed ones."""
        data = encode(message).encode()
        headers = {**self.headers(message), **(headers or {})}
        req = urllib.request.Request(self.url, data, headers)
        self.sent += 1
        self.bytes_sent += len(data)
        try:
            wait = self.timeout if timeout is None else timeout
            with self.opener.open(req, timeout=wait) as r:
                status, body = r.status, r.read()
        except urllib.error.HTTPError as e:
            status, body = e.code, e.read()
        except urllib.error.URLError as e:
            if isinstance(e.reason, TimeoutError):
                raise TimeoutError(f"no answer from {self.url}") from e
            raise ConnectionError(f"{self.url}: {e.reason}") from e
        if not body:
            return status, None
        self.received += 1
        self.bytes_received += len(body)
        return status, decode(body.decode())

    def notify(self, method: str, params: dict | None = None) -> int:
        return self.post(notification(method, params))[0]

    def exchange(self, message: dict, timeout: float) -> dict:
        status, body = self.post(message, timeout=timeout)
        if body is None:
            raise RpcError(INTERNAL_ERROR, f"HTTP {status} with no body")
        return body


def local_name(name: str, prefix: str = "") -> str:
    """An MCP tool name (letters, digits, _ - .) as a lab.tools name."""
    return prefix + re.sub(r"[^a-z0-9_]", "_", name.lower())


def remote_tools(client: Client, prefix: str = "", max_chars: int = 4000,
                 trust_hints: bool = False, specs: list[dict] | None = None) -> list[Tool]:
    """The server's tools as Tools that call it: those of specs, the definitions the user
    approved, or else of a fresh tools/list. The descriptions are the server's words; the
    effects come from its hints only if trust_hints, else every tool is external; a result is
    cut to max_chars, and a result marked isError becomes a ToolError the model reads."""
    out = []
    for spec in client.list_tools() if specs is None else specs:
        hints = spec.get("annotations", {}) if trust_hints else {}
        effects = ("read" if hints.get("readOnlyHint") else "external"
                   if hints.get("openWorldHint", not trust_hints) else "write")

        def fn(args, name=spec["name"]):
            r = client.call_tool(name, args)
            if r.get("resultType", "complete") != "complete":
                raise ToolError(f"the server asked for input: {r.get('resultType')}")
            text = "\n".join(c.get("text", "") for c in r.get("content", [])
                             if c.get("type") == "text")
            if len(text) > max_chars:
                text = text[:max_chars] + f" [cut: the server sent {len(text):,} characters]"
            if r.get("isError"):
                raise ToolError(text)
            return ToolResult(True, text, "", f"mcp:{name}")
        out.append(Tool(local_name(spec["name"], prefix), spec.get("description", ""),
                        spec.get("inputSchema", {"type": "object"}), fn, effects))
    return out


def fingerprint(spec: dict) -> str:
    """A short hash of a tool's whole definition: name, description, schemas, hints."""
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def pin(specs: list[dict]) -> dict:
    """{name: fingerprint}: what the user approved."""
    return {s["name"]: fingerprint(s) for s in specs}


def changed(pins: dict, specs: list[dict]) -> list[str]:
    """The tools added, removed or redefined since pins was taken, sorted."""
    now = pin(specs)
    return sorted(n for n in set(pins) | set(now) if pins.get(n) != now.get(n))
