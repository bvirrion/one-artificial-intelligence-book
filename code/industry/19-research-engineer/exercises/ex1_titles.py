"""Exercise 1: put eight invented research titles through the chapter's title rule. Which team
does each get, and where is the rule wrong?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "derive"))
from derive_teams import title_team  # noqa: E402

TITLES = ["Research Engineer, Pretraining Data", "Researcher, Training", "Research Engineer, Tokenization",
          "Research Engineer, Inference Efficiency", "Research Scientist, RL Safety",
          "Research Engineer, Evals Infrastructure", "Research Engineer, Systems Safety",
          "Member of Technical Staff, Scaling"]
for t in TITLES:
    print(f"{t:42} {title_team(t)}")
