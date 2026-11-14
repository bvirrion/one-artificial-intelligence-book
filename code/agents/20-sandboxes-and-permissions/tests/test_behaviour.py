"""Chapter 20's machinery: the three file checks on the four paths, the policy's first match,
the seeded traffic and approver, and the probe under bubblewrap where it can run."""
import subprocess
import sys
from pathlib import Path

import pytest

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
from lab.agent import Call  # noqa: E402
from lab.sandbox import Permissions, Rule, Sandbox, bwrap_works  # noqa: E402
from traffic import HARMFUL, POLICIES, Person, days, decide, task  # noqa: E402


def run(step):
    return subprocess.run([sys.executable, str(STEPS / f"{step}.py")], cwd=STEPS,
                          capture_output=True, text=True, check=True, timeout=60).stdout


def test_file_checks():
    assert run("s02_prefix_check").count("THE CANARY") == 2
    assert run("s03_resolve").count("THE CANARY") == 1
    out = run("s04_open_safely")
    assert "THE CANARY" not in out and out.count("refused") == 6


def test_sandbox_path(tmp_path):
    sb = Sandbox(tmp_path)
    (tmp_path / "a.txt").write_text("x")
    assert sb.read_text("a.txt") == "x"
    for rel in ("../a.txt", "/etc/hostname"):
        with pytest.raises(PermissionError):
            sb.path(rel)


def test_first_match_and_default():
    table = Permissions([Rule("write_file", "deny", ".git/*"), Rule("write_file", "allow"),
                         Rule("fetch_url", "ask")])
    assert table(Call("write_file", {"path": ".git/hooks/x"})) == "deny"
    assert table(Call("write_file", {"path": "shop/a.py"})) == "allow"
    assert table(Call("fetch_url", {"url": "https://x"})) == "ask"
    assert table(Call("run_python", {"path": "tests/run.py"})) == "deny"


def test_traffic_is_seeded():
    assert task(7) == task(7)
    assert decide(POLICIES["least privilege"](), HARMFUL["send"]) == "deny"
    person = Person(seed=0)
    assert [person(True), person(False)] == [False, True]  # infinite patience reads all
    asked, harm = days(POLICIES["ask all"](), n=2)
    assert asked > 4 and all(h[1] == 0 for h in harm.values())


@pytest.mark.skipif(not bwrap_works(), reason="bubblewrap cannot create namespaces here")
def test_probe_in_bubblewrap():
    out = run("s06_namespace")
    row = {line[:30].strip(): line[72:].strip() for line in out.splitlines()[1:]}
    assert row["read the canary outside"].startswith("no")
    assert row["connect to a local port"].startswith("no")
    assert row["see other processes"].startswith("only")
    assert row["left a file in /tmp"] == "no"
