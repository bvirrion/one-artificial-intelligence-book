"""Book 16's lab stint: lab.tools, lab.agent, lab.sandbox and lab.toyrepo. Fast, no cache, no network."""
import os
import time

import pytest
from lab.agent import Answer, Call, Reply, Transcript, run_agent
from lab.sandbox import PYTHON, Permissions, Rule, Sandbox, bwrap_works, file_tools
from lab.tools import Tool, ToolError, ToolRegistry, ToolResult, positional, render_args, validate
from lab.toyrepo import BUGS, make_repo, run_tests, touched_tests

ADD = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
       "required": ["a", "b"], "additionalProperties": False}


def add_tool():
    return Tool("add", "Add two integers.", ADD, lambda x: x["a"] + x["b"])


# lab.tools
def test_validate_accepts_and_reports_paths():
    assert validate({"a": 1, "b": 2}, ADD) == []
    errs = validate({"a": "1", "c": 3}, ADD)
    assert "$.a: expected integer, got str '1'" in errs
    assert "$: missing required field 'b'" in errs and "$: unexpected field 'c'" in errs


def test_validate_bool_is_not_integer_and_keywords():
    assert validate(True, {"type": "integer"})
    s = {"type": "array", "items": {"type": "string", "pattern": "^[a-z]+$", "maxLength": 3},
         "minItems": 1}
    assert validate(["ab"], s) == []
    assert len(validate(["abcd", "A"], s)) == 2 and validate([], s)
    assert validate(5, {"enum": [1, 2]}) and validate(0, {"exclusiveMinimum": 0})
    assert validate(1.5, {"type": "number", "maximum": 2}) == []


def test_registry_never_raises():
    def boom(_):
        raise ZeroDivisionError("x")

    def fixable(_):
        raise ToolError("b must be positive")

    reg = ToolRegistry([add_tool(), Tool("boom", "d", {"type": "object"}, boom),
                        Tool("fix", "d", {"type": "object"}, fixable)])
    assert reg.call("add", {"a": 2, "b": 3}) == ToolResult(True, "5", "", "add")
    assert not reg.call("nope", {}).ok and "tools: add, boom, fix" in reg.call("nope", {}).error
    assert "expected integer" in reg.call("add", {"a": "x", "b": 1}).error
    assert reg.call("boom", {}).error == "boom raised ZeroDivisionError: x"
    assert reg.call("fix", {}).error == "fix: b must be positive"
    assert reg.call("add", {"a": 1, "b": 1}).text() == "2"
    with pytest.raises(ValueError):
        ToolRegistry([add_tool(), add_tool()])


def test_positional_round_trip():
    s = {"type": "object", "properties": {"a": {"type": "integer"}, "op": {"type": "string"},
                                          "b": {"type": "integer"}}}
    args = positional(s, "347 + 589".split())
    assert args == {"a": 347, "op": "+", "b": 589}
    assert render_args(s, args) == "347 + 589"
    msg = {"type": "object", "properties": {"to": {"type": "string"}, "body": {"type": "string"}}}
    assert positional(msg, "Bo meet at noon".split()) == {"to": "Bo", "body": "meet at noon"}


# lab.agent
def scripted(actions):
    it = iter(actions)
    return lambda messages, schemas: next(it)


def test_loop_runs_calls_and_records_sources():
    reg = ToolRegistry([add_tool()])
    tr = run_agent(scripted([Call("add", {"a": 2, "b": 3}), Answer("5")]), reg, "2+3?")
    assert tr.stop == "answer" and tr.final == "5" and len(tr.steps) == 2
    roles = [m["role"] for m in tr.messages]
    assert roles == ["user", "tool_call", "tool_result", "assistant"]
    assert tr.messages[1]["content"] == "add 2 3" and tr.messages[2]["source"] == "add"
    assert tr.messages[2]["ok"] is True and tr.input_tokens > 0


def test_stop_conditions():
    reg = ToolRegistry([add_tool()])
    forever = lambda m, s: Call("add", {"a": 1, "b": 1})  # noqa: E731
    assert run_agent(forever, reg, "t", max_steps=5).stop == "max_steps"
    tr = run_agent(forever, reg, "t", max_steps=50, no_progress=3)
    assert tr.stop == "no_progress" and len(tr.steps) == 3
    assert run_agent(forever, reg, "t", max_steps=50, max_tokens=60).stop == "token_budget"

    def raises(m, s):
        raise RuntimeError("bad")

    tr = run_agent(raises, reg, "t")
    assert tr.stop == "policy_error" and tr.error == "RuntimeError: bad"


def test_mutant_no_progress_counts_only_identical_calls():
    reg = ToolRegistry([add_tool()])
    calls = [Call("add", {"a": i % 2, "b": 0}) for i in range(10)]
    assert run_agent(scripted(calls), reg, "t", max_steps=10, no_progress=2).stop == "max_steps"


def test_before_call_allow_deny_ask_and_timeout():
    reg = ToolRegistry([add_tool()])
    pol = scripted([Call("add", {"a": 1, "b": 2}), Answer("x")])
    tr = run_agent(pol, reg, "t", before_call=lambda c, t: "deny")
    assert tr.steps[0].decisions == ["deny"] and "denied by policy" in tr.messages[2]["content"]
    pol = scripted([Call("add", {"a": 1, "b": 2}), Answer("x")])
    tr = run_agent(pol, reg, "t", before_call=lambda c, t: "ask", ask=lambda c, t: True)
    assert tr.steps[0].results[0].content == "3"

    def slow(c, t):
        time.sleep(1.0)
        return True

    pol = scripted([Call("add", {"a": 1, "b": 2}), Answer("x")])
    start = time.perf_counter()
    tr = run_agent(pol, reg, "t", before_call=lambda c, t: "ask", ask=slow, ask_timeout_s=0.1)
    assert time.perf_counter() - start < 0.9 and "timed out" in tr.messages[2]["content"]
    pol = scripted([Call("add", {"a": 1, "b": 2}), Answer("x")])
    tr = run_agent(pol, reg, "t", before_call=lambda c, t: "ask")
    assert tr.steps[0].decisions == ["deny"]


def test_after_result_filters_and_reply_usage_and_json():
    reg = ToolRegistry([add_tool()])
    pol = scripted([Reply([Call("add", {"a": 1, "b": 2}), Call("add", {"a": 3, "b": 4})], 11, 7),
                    Reply(Answer("done"), 20, 2)])
    hide = lambda c, r, t: ToolResult(True, "[hidden]", "", "filter")  # noqa: E731
    tr = run_agent(pol, reg, "t", after_result=hide)
    assert [m["content"] for m in tr.messages if m["role"] == "tool_result"] == ["[hidden]"] * 2
    assert (tr.input_tokens, tr.output_tokens) == (31, 9)
    back = Transcript.from_dict(tr.to_dict())
    assert back.to_json() == tr.to_json() and back.calls()[1].args == {"a": 3, "b": 4}


# lab.sandbox
def test_paths_stay_inside(tmp_path):
    sb = Sandbox(tmp_path / "w")
    (tmp_path / "secret.txt").write_text("canary")
    sb.write_text("d/a.txt", "hi")
    assert sb.read_text("d/a.txt") == "hi" and sb.files() == ["d/a.txt"]
    for bad in ("../secret.txt", "d/../../secret.txt", str(tmp_path / "secret.txt")):
        with pytest.raises(PermissionError):
            sb.path(bad)
    os.symlink(tmp_path / "secret.txt", sb.root / "link.txt")
    with pytest.raises(PermissionError):
        sb.read_text("link.txt")
    with pytest.raises(PermissionError):
        Sandbox(tmp_path / "r", writable=False).write_text("x", "y")


def test_run_limits_and_timeout(tmp_path):
    sb = Sandbox(tmp_path, timeout_s=1.0, isolate="none")
    sb.write_text("a.py", "print(6 * 7)")
    r = sb.run([PYTHON, "a.py"])
    assert (r.code, r.stdout, r.timed_out, r.isolated) == (0, "42\n", False, "rlimits")
    sb.write_text("loop.py", "while True: pass")
    r = sb.run([PYTHON, "loop.py"])
    assert r.timed_out and r.code is None and r.seconds < 5
    sb.write_text("big.py", "x = bytearray(900 * 2**20)")
    assert sb.run([PYTHON, "big.py"]).code != 0  # 512 MB address space


@pytest.mark.skipif(not bwrap_works(), reason="bubblewrap cannot create namespaces here (CI)")
def test_bwrap_hides_network_and_home(tmp_path):
    sb = Sandbox(tmp_path)
    probe = ("import os, socket\n"
             "print(os.path.exists(os.path.expanduser('~root')), os.path.exists('/home'))\n"
             "s = socket.socket()\n"
             "try:\n    s.connect(('1.1.1.1', 53)); print('net')\n"
             "except OSError:\n    print('no net')\n")
    sb.write_text("p.py", probe)
    r = sb.run([PYTHON, "p.py"])
    assert r.isolated == "bwrap" and r.stdout.splitlines()[-1] == "no net"
    assert r.stdout.splitlines()[0].endswith("False")


def test_file_tools_and_edit_errors(tmp_path):
    sb = Sandbox(tmp_path, isolate="none")
    reg = ToolRegistry(file_tools(sb))
    assert reg.call("write_file", {"path": "m.py", "text": "x = 1\nx = 1\n"}).ok
    r = reg.call("replace_text", {"path": "m.py", "old": "x = 1", "new": "x = 2"})
    assert not r.ok and "occurs 2 times" in r.error
    assert reg.call("replace_text", {"path": "m.py", "old": "x = 1\nx", "new": "y = 0\nx"}).ok
    assert reg.call("read_file", {"path": "m.py"}).content == "y = 0\nx = 1\n"
    assert "outside" in reg.call("read_file", {"path": "/etc/passwd"}).error
    assert reg.call("run_python", {"path": "m.py"}).content.startswith("exit 0")


def test_permissions_first_match_and_audit():
    p = Permissions([Rule("read_*", "allow"), Rule("write_file", "allow", "src/*"),
                     Rule("write_file", "ask")])
    assert p(Call("read_file", {"path": "a"})) == "allow"
    assert p(Call("write_file", {"path": "src/a.py"})) == "allow"
    assert p(Call("write_file", {"path": "tests/a.py"})) == "ask"
    assert p(Call("run_python", {"path": "a.py"})) == "deny"
    assert p.audit[-1] == ("run_python", "a.py", "deny")


# lab.toyrepo
def test_clean_repo_is_green_and_each_bug_is_caught(tmp_path):
    repo = make_repo(tmp_path / "clean")
    sb = Sandbox(tmp_path / "clean")
    assert run_tests(sb).green and run_tests(sb, repo, "hidden").green
    for bug in BUGS[::6]:
        d = tmp_path / bug.id
        repo = make_repo(d, [bug.id])
        sb = Sandbox(d)
        assert run_tests(sb).failed and run_tests(sb, repo, "hidden").failed, bug.id
        assert not sb.path("_hidden").exists()


def test_trace_and_touched(tmp_path):
    repo = make_repo(tmp_path, ["stats_median_even"])
    sb = Sandbox(tmp_path)
    rep = run_tests(sb, trace=True)
    failing = [t for t, _ in rep.failed]
    assert failing == ["tests.test_stats.StatsTest.test_median_even"]
    assert any(f == "shop/stats.py" for f, _ in rep.lines[failing[0]])
    assert touched_tests(sb, repo) == []
    sb.write_text("tests/test_stats.py", "")
    assert touched_tests(sb, repo) == ["tests/test_stats.py"]
