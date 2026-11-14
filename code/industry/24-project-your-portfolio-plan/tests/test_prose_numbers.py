"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Every step reads a typed or derived table, so all are exact everywhere."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("From the published books, the best 240-hour plan covers 82\\,\\% of the role's weight, against 88\\,\\%",
     "s10_published", "6 projects, 240 hours; 82% of the role's weight"),
    ("against 88\\,\\% for the plan from the whole outline", "s10_published", "full plan: 88% of the role's weight"),
    ("Book~7's performance model and Book~13's vision-language model, are in books not yet published", "s10_published",
     "  not published: B7 ch. 28, B13 ch. 28"),
    ("they hold 50 of the outline's 70 project chapters", "s10_published", "published: 50 of 70 projects"),
    ("Book~5's long-document model, for language models", "s10_published", "B5 ch. 28, a long-document model"),
    ("Book~10's comparison of two serving designs, for inference", "s10_published",
     "B10 ch. 26, compare two serving designs"),
    ("It gives up accelerators, kernels, evaluation and multimodal work", "s10_published",
     "not covered: accelerators, distributed training, evaluation, kernels,"),
    ("named by 18, 12, 15 and 12\\,\\% of the postings", "s03_target", "  accelerators            18%"),
    ("it covers 19 of the 20 lines in 360 hours, nine projects", "s05_greedy",
     "9 projects, 360 hours; lines covered 19 of 20; uncovered: kubernetes"),
    ("one of which needs a rented GPU", "s05_greedy", "a fast attention kernel          new 3 (GPU tier)"),
    ("its first four projects reach 59\\,\\%", "s07_marginal", "  160     59%    75%"),
    ("the best four reach 75\\,\\%", "s06_budget", "4 projects, 160 hours; weight covered 75% of the role's"),
    ("Seventy projects in nineteen books, every one planned at 20 pages; four need a rented GPU", "s01_series",
     "all   70 projects in 19 books, 1,400 planned pages, 4 GPU tier"),
    ("a project takes 40 hours, between 30 and 60; all seventy take 2,800 hours, more than five years", "s02_hours",
     "all 70 projects: 2,800 hours; at 10 a week, 5.4 years"),
    ("Twenty lines, of which the first four are named by more than half the postings", "s03_target",
     "  python                  51%"),
    ("Machine learning is covered by 11 projects", "s04_cover", "  machine learning        11"),
    ("C++ and Rust by one each, and Kubernetes by none", "s04_cover", "lines no project covers: kubernetes"),
    ("Its last three projects add one line each", "s05_greedy", "B18 ch. 7 attack and harden your agent     new 1"),
    ("The first 40 hours bring 39 points", "s07_marginal", "   40     39%    39%"),
    ("The rule stops at 240 hours and 88\\,\\%", "s07_marginal", "stop at 240 hours"),
    ("Six projects, 24 weeks, ending on 2~May 2027", "s08_plan", "6 projects, 240 hours, 24 weeks, ending 2027-05-02"),
    ("The first milestone, on 13~December 2026, is Book~3's reproduction of double descent", "s08_plan",
     "2026-12-13  B3 ch. 30, reproduce double descent"),
    ("it will not cover distributed training, inference, Kubernetes or statistics", "s08_plan",
     "not covered, said so in the plan: distributed training, inference, kubernetes, statistics"),
    ("The plan passes; the greedy mutant fails on the budget alone", "s09_acceptance",
     "greedy   hours within 240               FAIL"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_hand_figures():
    s7 = (OUT / "s07_marginal.txt").read_text(encoding="utf8")
    assert "  240     87%    88%" in s7 and "  120     54%    67%" in s7
    assert "by 14 and 16 points" in TEX           # 67.3 - 53.7 and 75.0 - 59.4, from coverage.csv
    cov = (ROOT / "figdata/industry" / HERE.name / "coverage.csv").read_text(encoding="utf8")
    assert "120,53.7,67.3" in cov and "160,59.4,75.0" in cov
    assert "the last 120 bring 8" in TEX and "360,96.5,96.5" in cov and "240,87.3,88.2" in cov
    assert "named by 18, 21, 21 and 10\\,\\% of the postings and together 12\\,\\% of the role's weight" in TEX
    s3 = (OUT / "s03_target.txt").read_text(encoding="utf8")
    for k, v in (("distributed training", 18), ("inference", 21), ("kubernetes", 21), ("statistics", 10)):
        assert re.search(rf"{k} +{v}%", s3), k
    assert "Kubernetes is named by 21\\,\\%" in TEX and "(35, 9, 12, 16 and 6)" in TEX
    for name in ("coverage", "timeline"):
        assert (ROOT / "figdata/industry" / HERE.name / f"{name}.csv").exists()
