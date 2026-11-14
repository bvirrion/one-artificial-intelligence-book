"""Every number in chapter 15's solutions: each exercise script runs, and its output holds the
numbers the solution quotes. Timings (ex5, the weekend problem's Parts II-IV) are MEASURED:
their order and size are checked, not their digits."""
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / f"parts/agents/solutions/{HERE.name}.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True,
                          text=True, cwd=EXERCISES, check=True, timeout=170).stdout


def check(out, lines, phrases):
    for line in lines:
        assert line in out, line
    for p in phrases:
        assert p in SOL, p


def test_ex1_ex2():
    check(run("ex1_batch.py"),
          ["'id': None, 'error': {'code': -32600, 'message': 'not a JSON-RPC 2.0 request'}",
           "alone, id 1 -> result", "alone, id 2 -> result"],
          ["one error, $-32600$, not a JSON-RPC 2.0 request, whose id is null"])
    check(run("ex2_errors.py"),
          ["read_note {'id': 0}: requests sent 0", "$.id: 0 must be at least 1",
           "read_note {'id': 99}: requests sent 1", "no note 99; the notes are numbered 1 to 40",
           "drop_note {'id': 3}: requests sent 1",
           "drop_note raised RpcError: -32602 unknown tool: drop_note"],
          ["with no request sent: \\texttt{\\$.id: 0 must be at least 1}",
           "\\texttt{drop\\_note raised RpcError: -32602 unknown tool: drop\\_note}"])


def test_ex3_ex4():
    check(run("ex4_restart.py"),
          ["no key   50 notes asked, 13 restarts, 0 lost, 63 rows written: 13 extra, "
           "9 notes written more than once",
           "--keyed  50 notes asked, 9 restarts, 0 lost, 50 rows written: 0 extra"],
          ["take 13 restarts and leave 63 rows: 13 extra, 9 notes written more than once",
           "With a key, 9 restarts and 50 rows, none twice"])
    check(run("ex3_meta.py"),
          ["8 requests, 2,262 bytes, of which _meta 1,424 (63%)",
           "one tools/call: 301 bytes, _meta 178", "the model's context: 331 tokens"],
          ["take 2\\,262 bytes, of which 1\\,424, 63\\,\\%, are", "301 bytes, 178 of them",
           "holds 331 tokens"])


def test_ex5_measured():
    out = run("ex5_http.py")
    t = {k: float(v) for k, v in re.findall(r"(in-process|stdio|HTTP)\s+([\d.]+) us", out)}
    assert t["in-process"] * 10 < t["stdio"] < t["HTTP"]
    assert "about 3.5 microseconds in-process, 195 over stdio and 1\\,090 over HTTP" in SOL


def test_ex6_ex7_ex8():
    check(run("ex6_names.py"),
          ["two servers, no prefix -> two tools named search_notes", "with prefixes -> 8 tools",
           "('read_note', 'read-note') -> ['read_note', 'read_note']",
           "('Read.Note', 'read_note') -> ['read_note', 'read_note']"],
          ["\\texttt{two tools named search\\_notes}", "the registry holds 8 tools"])
    out = run("ex7_origin.py")
    statuses = dict(line.rsplit(maxsplit=1) for line in out.splitlines())
    assert [statuses[k] for k in statuses] == ["200"] * 3 + ["403"] * 4
    assert "pass, with 200" in SOL and "get 403" in SOL
    check(run("ex8_cache.py"),
          ["relist before each call True : 15 requests, 18,336 bytes; run 16, final loss 1.80",
           "relist before each call False: 8 requests, 6,975 bytes; run 16, final loss 1.80",
           "fresh for 60,000 ms"],
          ["15 requests and 18\\,336 bytes", "8 and 6\\,975", "fresh for 60\\,000 ms"])


def test_problem():
    out = run("pb_latency.py")
    assert "9 requests, 9 responses, 7 tool calls; 2,512 bytes out, 3,366 back" in out
    assert "(1) 9 requests, 9 responses, 7 tool calls" in SOL
    assert "(2) 2\\,512 bytes out and 3\\,366 back" in SOL
    us = [float(x) for x in re.findall(r"([\d.]+) us", out)]
    assert us[0] * 10 < us[2] and us[0] <= us[1] and us[2] <= us[3]  # median <= p90
    ms = [float(x) for x in re.findall(r"([\d.]+) ms", out)]
    assert ms[0] < ms[1] < ms[2]  # in-process run < stdio run < a server's start
    assert "(11) 0.75 ms in-process and 2.61 ms over stdio" in SOL
    assert round((2.61 - 0.75) / 2.61, 1) == 0.7 and "About 70\\,\\%" in SOL
    assert 400 <= 65 / 0.150 < 450 and "(17) About 400 calls" in SOL
