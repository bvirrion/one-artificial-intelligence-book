"""Every number in chapter 17's solutions, checked against the exercise scripts' output. All read
the derived tables or fixed inputs, so all are exact everywhere."""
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
    has(run("ex1_equal_weight.py"), "Anthropic 35, OpenAI 11, xAI 12, Cohere 18, Scale AI 6",
        "machine learning             74%     69%       97%", "jax                          28%     23%",
        "pytorch                      40%     43%", "python                       49%     47%       51%       18%")
    has(SOL, "machine learning is named in 74\\,\\%", "the mean of the five firms' shares 69\\,\\%",
        "JAX moves from 28\\,\\% to 23\\,\\%", "PyTorch from 40\\,\\% to 43\\,\\%", "97\\,\\% of them",
        "Python from 18\\,\\% at OpenAI to 72\\,\\% at Cohere")
    has(run("ex2_where.py"), "evaluation                     34%      14%   0.40",
        "agents                         50%      24%   0.48", "safety                         33%      18%   0.55",
        "python                         47%      41%   0.89")
    has(SOL, "34\\,\\% of research postings", "14\\,\\% in their qualifications, a ratio of 0.40",
        "agents follow at 0.48 and safety at 0.55", "Python keeps 0.89")
    out = run("ex3_patterns.py")
    has(out, "Experience with C++ and Rust                   -         yes",
        "Strong C++17 skills                          yes         yes")
    has(run("ex4_titles.py"), "member of technical staff              0         0         0        17",
        "researcher                             0        14", "research (scientist|engineer)         48        18         0         3         8",
        "research families  52", "research families  39", "research families  19")
    has(SOL, "in 17 titles, against 19 Cohere postings", "48 at Anthropic, against 52",
        "18 at OpenAI, against 39", "8 at Scale AI, against 11", "3 at Cohere, against 19", "against 12")
    has(run("ex5_sample.py"), "agreement  17/20 = 85%, 95% interval 64% to 95%",
        "precision  14/16 = 88%, 95% interval 64% to 97%", "p = 0.85: 196")
    has(SOL, "64\\,\\% to 95\\,\\%", "14 of 16, 88\\,\\%, interval 64\\,\\% to 97\\,\\%", "needs 196 postings")
    has(run("ex6_distance.py"), "research scientist: research engineer (0.08)",
        "software engineering: applied AI and data science (0.11)", "infra          0.40     0.34     0.00     0.12")
    has(SOL, "nearest, at 0.08", "0.11 from applied AI and 0.12 from infrastructure", "0.34 to 0.40")
    has(run("ex7_threshold.py"), "wide 15%, rare 3%: off the path 15, rare on it 1",
        "wide 25%, rare 5%: off the path 8, rare on it 3", "wide 35%, rare 10%: off the path 4, rare on it 3;"
        " res.eng off: [2], infra rare: [8]")
    has(SOL, "15 books are flagged off a path and 1 rare", "8 and 3", "4 and 3")
    has(run("ex8_snapshot.py"), "multi-agent                             4%    6%   0.79",
        "topics with |z| > 1.96: 0 of 51")
    has(SOL, "None of the 51 topics", "is 0.79")


def test_problem():
    out = run("pb_map.py")
    has(out, "not in the book table: ['adversarial']", "nearest training infra 0.35",
        "safeguards      top: safety 100%, evaluation 50%; nearest applied 0.54",
        "research        14 lines,  86% covered, 2 tools; B2 29%, B3 29%, B5 29%, B9 14%",
        "training infra  14 lines,  50% covered, 7 tools; B7 29%, B8 14%",
        "inference       15 lines,  53% covered, 7 tools; B10 33%, B7 20%",
        "applied         11 lines,  64% covered, 4 tools; B5 27%, B16 27%, B11 9%",
        "safeguards      12 lines,  75% covered, 2 tools; B18 50%, B5 8%, B11 8%, B2 8%",
        "in four or more families: python 5, language models 4",
        "safeguards research", "83% covered, Book 18 58%")
    has(SOL, "0.35 apart", "0.54 away", "Research 86\\,\\%, training infrastructure 50\\,\\%, inference 53\\,\\%",
        "from 75\\,\\% to 83\\,\\% covered, and Book~18 from 50\\,\\% to 58\\,\\%",
        "Book~10, with 33\\,\\%", "Book~18 (50\\,\\%), then 5, 11 and 2 (8\\,\\% each)")
