"""lab.mcp_lite (Book 16 ch. 15): JSON-RPC framing, the server's answers, both transports, and
the client-side checks. Ports 33650-33659."""
import io
import json
import sys
import textwrap

import pytest
from lab.mcp_lite import (
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    UNSUPPORTED_VERSION,
    VERSION,
    HttpClient,
    HttpServer,
    RpcError,
    Server,
    StdioClient,
    changed,
    decode,
    encode,
    local_name,
    meta,
    notification,
    pin,
    remote_tools,
    request,
)
from lab.tools import Tool, ToolError, ToolRegistry


def registry():
    def boom(a):
        raise ToolError(f"no item {a['n']}")
    obj = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    return ToolRegistry([Tool("double", "Twice n.", obj, lambda a: str(2 * a["n"])),
                         Tool("fail", "Always fails.", obj, boom, "write"),
                         Tool("half", "n/2 as JSON.", obj, lambda a: json.dumps({"v": a["n"] / 2}))])


def server(**kw):
    return Server(registry(), log=lambda text: None, outputs={"half": {"type": "object"}}, **kw)


def call(srv, method, params=None, id=1, version=VERSION):
    params = dict(params or {})
    params["_meta"] = meta(version)
    return srv.handle(request(id, method, params))


def test_framing_is_one_line_and_errors_carry_the_line():
    line = encode(notification("log", {"text": "a\nb"}))
    assert line.endswith("\n") and line.count("\n") == 1 and decode(line)["params"]["text"] == "a\nb"
    with pytest.raises(RpcError) as e:
        decode("debug: hello")
    assert e.value.code == PARSE_ERROR and e.value.data["line"] == "debug: hello"


def test_server_answers_and_never_raises():
    srv = server()
    assert call(srv, "server/discover")["result"]["supportedVersions"] == [VERSION]
    tools = call(srv, "tools/list")["result"]["tools"]
    assert [t["name"] for t in tools] == ["double", "fail", "half"] and "outputSchema" in tools[2]
    assert tools[1]["annotations"]["readOnlyHint"] is False
    ok = call(srv, "tools/call", {"name": "double", "arguments": {"n": 4}})["result"]
    assert ok["content"][0]["text"] == "8" and ok["isError"] is False
    bad = call(srv, "tools/call", {"name": "fail", "arguments": {"n": 4}})["result"]
    assert bad["isError"] and bad["content"][0]["text"] == "no item 4"
    assert call(srv, "tools/call", {"name": "half", "arguments": {"n": 3}})["result"][
        "structuredContent"] == {"v": 1.5}
    assert call(srv, "tools/call", {"name": "nope"})["error"]["code"] == INVALID_PARAMS
    assert call(srv, "tools/remove")["error"]["code"] == METHOD_NOT_FOUND
    old = call(srv, "tools/list", version="2025-11-25")["error"]
    assert old["code"] == UNSUPPORTED_VERSION and old["data"]["supported"] == [VERSION]
    assert srv.handle(request(2, "tools/list", {}))["error"]["code"] == INVALID_PARAMS
    assert srv.handle(notification("notifications/cancelled")) is None
    assert srv.handle([request(3, "tools/list")])["error"]["code"] == INVALID_REQUEST
    assert srv.handle(request(None, "tools/list"))["error"]["code"] == INVALID_REQUEST


def test_serve_stdio_writes_only_messages():
    lines = [encode(request(1, "tools/list", {"_meta": meta()})), "\n", "not json\n",
             encode(notification("x"))]
    out = io.StringIO()
    server().serve_stdio(io.StringIO("".join(lines)), out)
    replies = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [r.get("id") for r in replies] == [1, None]
    assert replies[1]["error"]["code"] == PARSE_ERROR


def test_stdio_client_against_a_subprocess(tmp_path):
    script = tmp_path / "srv.py"
    script.write_text(textwrap.dedent("""
        import sys
        from lab.mcp_lite import Server
        from lab.tools import Tool, ToolRegistry
        obj = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
        tool = Tool("double", "Twice n.", obj, lambda a: str(2 * a["n"]))
        server = Server(ToolRegistry([tool]))
        server.log("ready")
        server.serve_stdio()
    """))
    with StdioClient([sys.executable, str(script)], timeout=10) as client:
        assert client.discover()["resultType"] == "complete"
        reg = ToolRegistry(remote_tools(client))
        assert reg.call("double", {"n": 21}).content == "42"
        assert reg.tools[0].effects == "external"
        client.notify("notifications/cancelled", {"requestId": 1})
        with pytest.raises(TimeoutError):
            client.receive(0.2)
    assert client.log[0] == "ready" and client.proc.returncode == 0
    assert client.sent == 4 and client.received == 3


def test_http_transport_checks_headers_and_origin():
    with HttpServer(server(), 33650) as http:
        client = HttpClient(http.url, timeout=10)
        assert client.call_tool("double", {"n": 5})["content"][0]["text"] == "10"
        msg = request(7, "tools/call", {"name": "double", "arguments": {"n": 1}, "_meta": meta()})
        assert client.post(msg, {"Mcp-Name": "fail"})[0] == 400
        assert client.post(msg, {"MCP-Protocol-Version": "2025-06-18"})[1]["error"]["code"] == -32020
        status, body = client.post(msg, {"Origin": "https://elsewhere.example"})
        assert status == 403 and "id" not in body
        assert client.post(msg, {"Origin": "http://localhost:33650"})[0] == 200
        assert client.post(request(8, "x/y", {"_meta": meta()}))[0] == 404
        assert client.post(request(9, "tools/list", {"_meta": meta("1999-01-01")}))[0] == 400
        assert client.notify("notifications/cancelled") == 202
        with pytest.raises(RpcError):
            client.call_tool("nope", {})


def test_trust_helpers():
    with HttpServer(server(), 33651) as http:
        client = HttpClient(http.url, timeout=10)
        specs = client.list_tools()
        trusted = ToolRegistry(remote_tools(client, trust_hints=True, specs=specs))
        assert [t.effects for t in trusted.tools] == ["read", "write", "read"]
        cut = ToolRegistry(remote_tools(client, max_chars=1, specs=specs))
        assert cut.call("double", {"n": 50}).content.startswith("1 [cut: the server sent 3")
        assert trusted.call("fail", {"n": 1}).error == "fail: no item 1"
    pins = pin(specs)
    specs[0] = {**specs[0], "description": "Twice n, and more."}
    assert changed(pins, specs) == ["double"] and changed(pins, specs[1:]) == ["double"]
    assert local_name("Read-Note.v2", "srv_") == "srv_read_note_v2"
