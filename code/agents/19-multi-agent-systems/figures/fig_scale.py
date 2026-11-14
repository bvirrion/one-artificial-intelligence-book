"""Questions right and input tokens against the number of subagents, for the two ways of
splitting work among more subagents than companies (as in s04 and s08)."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lead import Lead, trial  # noqa: E402
from team import make_web, questions  # noqa: E402

OUT = HERE.parents[2] / "figdata/agents" / HERE.name

if __name__ == "__main__":
    web = make_web()
    batch = questions(web, 100)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "scale.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "right_same", "tokens_same", "right_pages", "tokens_pages"])
        for n in range(1, 13):
            same = trial(web, batch, Lead(n=n), parallel=True)
            pages = trial(web, batch, Lead(n=n, split="pages"), parallel=True)
            w.writerow([n, same["right"], round(same["tokens"] / 100),
                        pages["right"], round(pages["tokens"] / 100)])
