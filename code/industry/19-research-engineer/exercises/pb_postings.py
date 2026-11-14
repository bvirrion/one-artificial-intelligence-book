"""Weekend problem: three invented postings, all titled 'Member of Technical Staff'. Classify each
by its lines with the chapter's text patterns, map each line to the books of this series through
keyword_books.csv (or, if none, to what it asks for), and compute each posting's coverage share:
the share of its lines that some book covers."""
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "code/industry/19-research-engineer/derive"))
from derive_teams import GAPS, TEAMS, TEXT  # noqa: E402

POSTINGS = {
    "A": ["Scale pretraining runs across thousands of GPUs and keep them stable.",
          "Build data pipelines that filter and deduplicate web text.",
          "Write fast attention kernels in CUDA or Triton.",
          "Run scaling-law experiments to choose model size and data mixture.",
          "Strong Python and C++.",
          "Experience with distributed training in PyTorch or JAX.",
          "Comfortable debugging numerical problems in mixed precision.",
          "You communicate clearly in writing."],
    "B": ["Train reward models from human preference data.",
          "Build reinforcement learning environments for coding tasks.",
          "Fine-tune language models with RLHF and its successors.",
          "Design evals that catch regressions before a release.",
          "Experience with PyTorch.",
          "5+ years of software engineering.",
          "Familiarity with annotation vendors and labelling guidelines.",
          "You enjoy ambiguous problems."],
    "C": ["Build an evaluation harness that runs hundreds of benchmarks nightly.",
          "Design evals for agents that use tools.",
          "Measure contamination between training data and benchmarks.",
          "Report results with confidence intervals from statistics, not single runs.",
          "Experience with A/B tests and experimental design.",
          "Python and Kubernetes.",
          "A PhD or publications in machine learning.",
          "Work closely with post-training teams."],
}
KW = [(r["keyword"], re.compile(r["pattern"]), [b for b in r["books"].split(";") if b])
      for r in csv.DictReader((ROOT / "data/industry/keyword_books.csv").open(encoding="utf8"))]


def team(lines):
    t = " ".join(lines).lower()
    score = {k: len(re.findall(rx, t)) for k, rx in TEXT.items()}
    return max(TEAMS, key=lambda k: score[k]), score


def line_map(line):
    s = line.lower()
    books = sorted({b for _, rx, bs in KW if rx.search(s) for b in bs}, key=int)
    words = [k for k, rx, _ in KW if rx.search(s)]
    if books:
        return f"books {', '.join(books)}", words
    return next((g for g, rx in GAPS.items() if re.search(rx, s)), "other"), words


share = {}
for name, lines in POSTINGS.items():
    t, score = team(lines)
    print(f"posting {name}: team {t}; scores " + ", ".join(f"{k} {v}" for k, v in score.items() if v))
    covered = 0
    for i, line in enumerate(lines, 1):
        m, words = line_map(line)
        covered += m.startswith("books")
        print(f"  {i}. {m:28} {'; '.join(words)}")
    share[name] = covered / len(lines)
    print(f"  coverage share: {covered} of {len(lines)} = {share[name]:.0%}")
print("per-posting coverage share:", ", ".join(f"{k} {v:.0%}" for k, v in share.items()))
