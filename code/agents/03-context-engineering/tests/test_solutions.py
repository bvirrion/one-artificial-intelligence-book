"""Every number in chapter 3's solutions: the problem's parts are recomputed from pb_packing's functions (no model);
the reference tests run the exercise scripts and check what the solutions quote from them."""
import random
import re
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/agents/solutions/03-context-engineering.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True,
                          cwd=EXERCISES, check=True).stdout


def test_arithmetic():
    assert round(1 + (7936 - 661 - 62) / 297.4, 1) == 25.3 and "$t = 1 + 7\\,213 / 297.4 = 25.3$" in SOL
    assert 7936 - 661 - 62 == 7213
    assert round(0.95**30, 2) == 0.21 and round(0.95**4, 2) == 0.81 and round(0.95**10, 2) == 0.60
    assert 2**6 == 64 and 2**14 == 16384 and f"{2**40:.1e}" == "1.1e+12" and 40 * 7936 == 317440
    assert round(7476737 / 50) == 149535 and round(7482571 / 50) == 149651
    assert round(8 / 38, 2) == 0.21
    for policy, sent, share in (("compact", 155715, 0.850), ("clear", 128995, 0.472), ("pinned", 230830, 0.594),
                                ("truncate", 232885, 0.497)):
        assert sent * (1 - 0.9 * share) >= 155715 * (1 - 0.9 * 0.850) - 1, policy  # compaction's bill is smallest


def test_problem():
    pb = runpy.run_path(str(EXERCISES / "pb_packing.py"), run_name="test")
    items = pb["case"](random.Random(3), 6)
    assert [s for s, _ in items] == [273, 408, 97, 295, 511, 517]
    chosen = pb["greedy"](items, 900)
    assert sorted(chosen) == [0, 2, 3] and sum(items[i][0] for i in chosen) == 665
    assert f"{pb['value'](items, chosen):.4f}" == "1.0895" == f"{pb['best'](items, 900):.4f}"
    assert f"{pb['fractional'](items, 900):.4f}" == "1.3011"
    assert f"{1.0895 + 235 / 408 * 0.3673:.4f}" == "1.3011"
    bad = [(10, 1.0), (1000, 99.0)]
    assert pb["value"](bad, pb["greedy"](bad, 1000)) == 1.0 and pb["best"](bad, 1000) == 99.0
    for q in ("items 2, 0 and 3, 665 tokens and 1.0895", "$1.0895 + (235/408) \\times 0.3673 = 1.3011$",
              "Mean 0.9851, worst 0.8933, optimal in 104 of 200", "Drop-oldest 2.8023, greedy 3.2718, best 3.2718",
              "$40 \\times 7\\,936 = 317\\,440$ cells"):
        assert q in SOL, q


@pytest.mark.reference
def test_problem_output():
    out = run("pb_packing.py")
    for s in ("greedy takes [0, 2, 3], value 1.0895; best 1.0895; fractional bound 1.3011",
              "greedy / best: mean 0.9851, worst 0.8933, optimal in 104", "greedy 1.0, best 99.0",
              "Part IV: drop-oldest 2.8023, greedy 3.2718, best 3.2718"):
        assert s in out, s


@pytest.mark.reference
@pytest.mark.parametrize("script,printed,quoted", [
    ("ex1_overflow_turn.py", "fixed sections 661, rule 62, mean turn 297.4 tokens", "about 297.4 tokens each"),
    ("ex1_overflow_turn.py", "predicted overflow: turn 25.3", "= 25.3$"),
    ("ex2_orphans.py", "4 of 40", "In 4 of the 40 requests"),
    ("ex2_orphans.py", "turn 40: the oldest kept message is the result of turn 14", "the result of turn 14"),
    ("ex3_section_budget.py", "retrieved budget 150: passages dropped 1, retrieved 105 tokens, history 7310 tokens",
     "the section keeps 105 and the history 7\\,310"),
    ("ex3_section_budget.py", "retrieved budget 240: passages dropped 0, retrieved 210 tokens, history 6897 tokens",
     "210 tokens and the history 6\\,897"),
    ("ex4_cache_policies.py", "clear     sent 128995, cached 47.2%; from turn 25 53.2%",
     "clear & 128\\,995 & 47.2\\,\\% & 53.2\\,\\%"),
    ("ex4_cache_policies.py", "compact   sent 155715, cached 85.0%; from turn 25 86.8%",
     "compact & 155\\,715 & 85.0\\,\\% & 86.8\\,\\%"),
    ("ex4_cache_policies.py", "truncate  sent 232885, cached 49.7%; from turn 25 16.9%",
     "truncate & 232\\,885 & 49.7\\,\\% & 16.9\\,\\%"),
    ("ex5_keep_last.py", "keep last 20: tokens sent   197845, facts held at turn 40 4.10 of 8", "20 & 197\\,845 & 4.10"),
    ("ex5_keep_last.py", "keep last 40: tokens sent   213425, facts held at turn 40 5.70 of 8", "40 & 213\\,425 & 5.70"),
    ("ex5_keep_last.py", "keep last  2: tokens sent    95305, facts held at turn 40 0.30 of 8", "2 & 95\\,305 & 0.30"),
    ("ex6_trigger.py", "trigger  0.3: compactions 30.5, tokens sent    91437, reports right 0 of 20",
     "30.5 compactions per session, 91\\,437 tokens and no report right"),
    ("ex6_trigger.py", "trigger 0.95: compactions  1.0, tokens sent   164082, reports right 15 of 20",
     "at 95\\,\\%, 1.0, 164\\,082 and 15"),
    ("ex8_notes.py", "clear + notes: reports right 50 of 50, tokens sent 128477 a session, 8.0 notes at turn 40",
     "for 128\\,477 tokens a session with 8.0 notes"),
])
def test_exercise(script, printed, quoted):
    assert printed in run(script) and quoted.replace("\\\\", "\\") in SOL


@pytest.mark.reference
def test_exercise_7_runs_the_assistant():
    out = run("ex7_turns.py")
    for s in (" 6 turns: rule kept 272 (follows 267); cut  28 (follows   9)",
              "10 turns: rule kept   0 (follows   0); cut 300 (follows 138)"):
        assert s in out, s
    assert "in 149, 138 and 143 of 300 for 8, 10 and 12 turns" in SOL
