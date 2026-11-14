"""A week's work for each method against the number of updates a week, at 100 000 questions
a week, in tokens read by the model, a token trained counting three, forward and backward:
cost.csv, and the crossing of retrieval and fine-tuning: breakeven.csv. The prompt holds the
whole catalogue, as if a window were large enough."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/agents" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
from catalogue import CATALOGUE, index  # noqa: E402
from lab.reader import encode, passages, prompt  # noqa: E402
from tune import load  # noqa: E402

QUESTIONS = 100_000
store, asked = index(CATALOGUE), [f.question() for f in CATALOGUE]
alone = sum(len(encode(prompt(q, []))) for q in asked) / 400  # the question, no passage
found = sum(len(encode(prompt(q, [c.text for c in store.search(q, 2, mode="lexical")])))
            for q in asked) / 400
whole = sum(len(encode(" " + p)) + 2 for p in passages(CATALOGUE))  # as in s01_catalogue.py
per = {"prompt": alone + whole, "retrieve": found, "finetune": alone}  # tokens a question
retrain = 3 * load(month=1)[1]["tokens"]
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "cost.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["updates", "prompt", "retrieve", "finetune"])
    for k in range(-20, 21):
        u = 10 ** (k / 10)
        w.writerow([f"{u:.4g}", f"{QUESTIONS * per['prompt']:.6g}",
                    f"{QUESTIONS * per['retrieve']:.6g}",
                    f"{QUESTIONS * per['finetune'] + u * retrain:.6g}"])
with open(OUT / "breakeven.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["updates", "cost"])
    u = QUESTIONS * (per["retrieve"] - per["finetune"]) / retrain
    w.writerow([f"{u:.4g}", f"{QUESTIONS * per['retrieve']:.6g}"])
