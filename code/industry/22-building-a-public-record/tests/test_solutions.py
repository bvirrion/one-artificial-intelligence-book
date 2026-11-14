"""Every number in chapter 22's solutions, checked against the exercise scripts' output. All read
the derived tables or fixed inputs, so all are exact everywhere; exercises 3 and 4 also read this
working tree's project folders."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / f"parts/industry/solutions/{HERE.name}.tex").read_text(encoding="utf8").split())


def run(script):
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES,
                          check=True, timeout=600).stdout


def has(out, *strings):
    for s in strings:
        assert s in out, s


def test_exercises():
    has(run("ex1_deselected.py"), "20-project-modernise-your-gpt                run  19, deselected  35",
        "28-project-a-long-document-model             run  14, deselected  63",
        "26-project-compare-two-serving-designs       run  27, deselected  39",
        "297 of 1812 collected tests deselected (16%)")
    has(SOL, "runs 19 tests and deselects 35", "runs 14 and deselects 63", "runs 27 and deselects 39",
        "297 of 1,812 collected tests are deselected, 16\\,\\%")
    has(run("ex2_hour.py"), "at least 42 minutes in all; stopped at the limit: 1", "finished: 35 projects")
    has(SOL, "at least 42 minutes in all", "35 projects finish")
    has(run("ex3_outputs.py"), "04-project-a-puzzle-solving-agent        first 12, now 12, outputs 12",
        "a .py file that is not a step: fifteen_swapped.py", "steps the first count missed: sh",
        "26-project-a-small-research-platform     first 11, now 10, outputs 10",
        "a .py file that is not a step: sweep.py",
        "30-project-spec-to-assistant             first 16, now 15, outputs 15",
        "a .py file that is not a step: project.py",
        "08-project-a-fast-model-on-a-laptop      first  6, now 15, outputs 15",
        "16-project-a-small-serving-engine        first  7, now 14, outputs 14",
        "steps the first count missed: cpp, rs, sh", "projects with one output per step: 36 of 36")
    has(SOL, "Five projects differ", "counts 6 steps by the first definition and 15 now", "small serving engine 7 and 14",
        "research platform counts 11 and 10", "16 and 15", "counts 12 both ways", "all 36 projects have one output")
    for d in ("distributed/26-project-a-small-research-platform/steps/sweep.py",
              "post-training/30-project-spec-to-assistant/steps/project.py",
              "classical-ml/04-project-a-puzzle-solving-agent/steps/fifteen_swapped.py",
              "inference/16-project-a-small-serving-engine/steps/s07_router.rs"):
        assert (ROOT / "code" / d).exists(), d
    out = run("ex4_machine.py")
    has(out, "s07_lstsq        NumPy 2.2.6", "s02_manifest     python 3.10.12",
        "17-project-a-reproducible-training-run         3 of 8",
        "s15_threads      1 thread(s): digest", "s01_launch       lock {'numpy': '2.2.6', 'torch': '2.14.0+cpu'}")
    assert out.count("\nbook ") + out.startswith("book ") == 4 and "cluster" not in out and "peroxide" not in out
    has(SOL, "All four, in part", "in 3 of its 8 outputs", "9 of 14 outputs")
    has(run("ex5_weights.py"), "weighted: 7 points 4, 6 points 28, 4 points 3, 3 points 1",
        "lowest weighted: 22-project-a-reasoning-model (3 of 8)", "pairs whose order the weights reverse: 0")
    has(SOL, "7 points for 4 projects, 6 for 28, 4 for 3 and 3 for 1", "lowest at 3 of 8")
    has(run("ex6_books.py"), "post-training                         2 of 4              4 of 4              0 of 4",
        "inference                             1 of 3", "mathematics                           2 of 4              1 of 4",
        "classical-ml                          1 of 5")
    has(SOL, "compute in none of its 4 projects", "inference training details in 1 of 3", "1 of 4",
        "training details in 1 of 5", "long steps = 0")
    assert "long steps = 0" in (ROOT / "code/inference/16-project-a-small-serving-engine/steps/s03_worker.cpp").read_text()
    has(run("ex7_agree.py"), "score 4 and checklist full 3; score 4 only 1; checklist only 8; neither 24")
    has(SOL, "Three projects have four points and the full checklist, 1 has four points only, 8 the full "
        "checklist only, and 24 neither")
    has(run("ex8_pull_requests.py"), "new optimiser option   missing: discussion on an issue first",
        "fix NaN in a loss      missing: a runnable reproducer", "typo in docs           ready",
        "faster kernel          missing: tests for the feature; covering tests passing locally")


def test_problem():
    out = run("pb_grade.py")
    has(out, "A reproduction of a published result            4          3     2      55  yes",
        "B merged library contribution                   2          1     1      15  yes",
        "C fine-tuning notebook and blog post            1          2     2     390  no",
        "D benchmark leaderboard entry                   3          2     1      40  no",
        "E GPT from scratch on a small corpus            3          3     3      15  yes",
        "by rerunnability plus clarity: A, E, D, B, C", "without E's fast run, E takes 95 minutes",
        "verifiable in an hour: A, B, E")
    has(SOL, "\\textbf{1.} A 4, B 2, C 1, D 3, E 3.", "\\textbf{6.} A 3, B 1, C 2, D 2, E 3.",
        "\\textbf{7.} A 2, B 1, C 2, D 1, E 3", "A 7, E 6, D 5, then B and C at 3",
        "\\textbf{11.} A 55, B 15, C 390, D 40, E 15.", "\\textbf{12.} 95 minutes", "\\textbf{16.} A, B, E.",
        "the top three are A, E, D", "take 55, 15 and 15 minutes")
