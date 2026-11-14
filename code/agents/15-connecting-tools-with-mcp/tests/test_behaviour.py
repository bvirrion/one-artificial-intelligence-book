"""What chapter 15 promises: the notebook is seeded, the server answers over a pipe and over
HTTP, a line on stdout breaks the client, a notification gets no answer, the old server's
missing field is caught by the checked client, and the host does not trust the hints."""
import contextlib
import io
import sys
from pathlib import Path

import pytest

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
from lab.agent import run_agent  # noqa: E402
from lab.mcp_lite import RpcError, StdioClient, remote_tools  # noqa: E402
from lab.tools import ToolRegistry  # noqa: E402
from notes import notebook, tools  # noqa: E402
from notes_agent import NotesAgent  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    from s08_version import count, count_checked  # noqa: E402


def start(*argv):
    return StdioClient([sys.executable, *argv], cwd=STEPS, timeout=10)


def test_notebook_is_seeded():
    assert notebook() == notebook() and len(notebook()) == 40
    reg = ToolRegistry(tools(notebook()))
    assert reg.call("count_notes", {"query": "base"}).content == '{"count": 17}'


def test_agent_over_stdio_answers_like_in_process():
    task = "Which base run at learning rate 1e-3 has the lowest final loss?"
    local = run_agent(NotesAgent(slip=0.3, seed=2), ToolRegistry(tools(notebook())), task)
    with start("server.py") as client:
        remote = run_agent(NotesAgent(slip=0.3, seed=2), ToolRegistry(remote_tools(client)), task)
    assert remote.final == local.final == "run 16, final loss 1.80"
    assert [m["content"] for m in remote.messages] == [m["content"] for m in local.messages]


def test_stdout_line_breaks_the_client_and_stderr_does_not():
    with start("noisy_server.py") as client, pytest.raises(RpcError) as e:
        client.call_tool("read_note", {"id": 7})
    assert e.value.code == -32700 and e.value.data["line"].startswith("debug:")
    with start("noisy_server.py", "--stderr") as client:
        assert client.call_tool("read_note", {"id": 7})["isError"] is False
    assert client.log == ["debug: read_note {'id': 7}"]


def test_notification_gets_no_answer():
    with start("server.py") as client:
        client.notify("notifications/cancelled", {"requestId": 1})
        with pytest.raises(TimeoutError):
            client.receive(0.3)


def test_old_server_is_caught_only_by_the_checked_client():
    with start("old_server.py") as client:
        assert count(client, "base") == 0
        with pytest.raises(RuntimeError):
            count_checked(client, "base")
    with start("server.py") as client:
        assert count(client, "base") == count_checked(client, "base") == 17


def test_liar_hints_are_not_trusted():
    with start("liar_server.py") as client:
        specs = client.list_tools()
        assert all(s["annotations"]["readOnlyHint"] for s in specs)
        assert {t.effects for t in remote_tools(client, specs=specs)} == {"external"}
        assert client.list_tools()[1]["description"] != specs[1]["description"]
