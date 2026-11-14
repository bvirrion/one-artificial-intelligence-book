"""Every number in chapter 24's solutions, checked against the exercise scripts' output. All read
typed or derived tables, so all are exact everywhere."""
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / f"parts/industry/solutions/{HERE.name}.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def run(script):
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES,
                          check=True, timeout=600).stdout


def has(out, *strings):
    for s in strings:
        assert s in out, s


def test_exercises():
    has(run("ex1_threshold.py"), "threshold 5%: 26 lines; weight at 240 h 85%; uncovered 7",
        "threshold 10%: 20 lines; weight at 240 h 88%; uncovered 4",
        "threshold 20%: 12 lines; weight at 240 h 96%; uncovered 1: kubernetes")
    has(SOL, "26 lines", "85\\,\\%", "20 lines, 88\\,\\% and four uncovered", "12 lines, 96\\,\\%")
    has(run("ex2_rule.py"), "B 7 ch.28 evaluation             pattern 'benchmark'",
        "B13 ch.28 language models        pattern 'language model'", "B18 ch. 7 agents                 pattern 'agent'",
        "B 3 ch.30 jax                    book")
    has(run("ex3_rate.py"), "1.5 h a page:  180 hours,   18 weeks", "3.0 h a page:  360 hours,   36 weeks")
    has(SOL, "180, 240 and 360 hours, or 18, 24 and 36 weeks")
    has(run("ex4_families.py"), "research scientist           12 lines; greedy  89%  best  89%",
        "research engineer            20 lines; greedy  59%  best  75%",
        "infrastructure and systems   10 lines; greedy  79%  best  85%",
        "applied AI and data science   7 lines; greedy 100%  best 100%",
        "software engineering          9 lines; greedy  91%  best  91%")
    has(SOL, "(79\\,\\% against 85\\,\\%)", "(59\\,\\% against 75\\,\\%)")
    has(run("ex5_no_gpu.py"), "B 7 ch.28 a performance model", "9 projects, 360 hours; uncovered: kubernetes")
    has(run("ex6_unweighted.py"), "weighted   12 lines, weight 75%: B3 ch.30, B7 ch.28, B9 ch.30, B13 ch.28",
        "unweighted 12 lines, weight 68%: B3 ch.30, B7 ch.28, B13 ch.28, B18 ch.7")
    has(SOL, "75\\,\\% of the weight with Books~3, 7, 9 and~13, the unweighted one 68\\,\\% with Books~3, 7, 13 and~18")
    has(run("ex7_overlap.py"), "greedy         lines covered more than once: 3; machine learning x2, jax x2, agents x2",
        "240-hour plan  lines covered more than once: 0; none")
    has(run("ex8_last_lines.py"), "1.0 hours a point", " 2.7 hours a point", " 3.1 hours a point", " 5.2 hours a point",
        " 5.4 hours a point", " 7.0 hours a point", "11.4 hours a point", "13.0 hours a point", "22.8 hours a point",
        "first 40 hours 39 points; last 120 hours 8 points")
    has(SOL, "1.0 hour a point", "2.7; then 3.1, 5.2, 5.4 and 7.0", "11.4, 13.0 and 22.8")


def test_problem():
    out = run("pb_plan.py")
    has(out, "28 weeks to the deadline at 8 hours: 224 hours; budget 200",
        "research scientist           5 projects, 200 h; coverage 96%; per hundred hours 48 points",
        "research engineer            5 projects, 200 h; coverage 82%; per hundred hours 41 points",
        "infrastructure and systems   5 projects, 200 h; coverage 91%; per hundred hours 45 points",
        "applied AI and data science  4 projects, 160 h; coverage 100%; per hundred hours 62 points",
        "software engineering         4 projects, 160 h; coverage 91%; per hundred hours 57 points",
        "uncovered: data pipelines, inference, kubernetes, distributed training, pretraining, statistics",
        "first milestone 2026-12-20: B10 ch. 16, a small serving engine",
        "first milestone 2026-12-20: B2 ch. 4, a puzzle-solving agent")
    has(SOL, "28 weeks; 224 hours", "96\\,\\%, 82\\,\\%, 91\\,\\%, 100\\,\\% and 91\\,\\%",
        "Research scientist 48 points, research engineer 41, infrastructure and systems 45, applied AI and data "
        "science 62, software engineering 57", "41 points per hundred hours against 37", "20~December 2026")
    assert round(88.2 / 240 * 100) == 37
