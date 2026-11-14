"""Weekend problem: the catalogue changes every week. The tokens a question and the tokens a
retrain, measured as in s09_table.py; a week's model work for retrieval and for fine-tuning
at three volumes of questions and three rates of retraining; the rate above which retrieval
is cheaper; and the share right between retrains when a tenth of the facts change a week."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from catalogue import CATALOGUE, index  # noqa: E402
from lab.reader import encode, prompt  # noqa: E402
from tune import load  # noqa: E402

store, asked = index(CATALOGUE), [f.question() for f in CATALOGUE]
found = sum(len(encode(prompt(q, [c.text for c in store.search(q, 2, mode="lexical")])))
            for q in asked) / 400
alone = sum(len(encode(prompt(q, []))) for q in asked) / 400
retrain = 3 * load(month=1)[1]["tokens"]
patch = 3 * load(month=1, only="changed", steps=200, start={"month": 0})[1]["tokens"]
print(f"tokens a question: retrieve {found:.1f}, fine-tune {alone:.1f};"
      f" a retrain {retrain:,}, a patch {patch:,}")
for questions in (10_000, 100_000, 1_000_000):
    print(f"{questions:9,} questions a week: retrieve {questions * found:22,.0f}")
    for u in (0.25, 1, 7):
        work = questions * alone + u * retrain
        print(f"{'':10}fine-tune, {u:4} retrains a week {work:17,.0f}")
    saved = questions * (found - alone)  # the tokens a week fine-tuning saves on reading
    print(f"{'':10}retrieval cheaper above {saved / retrain:.3f} retrains a week,"
          f" or {saved / patch:.2f} patches")
print(f"questions a week at which one retrain a week pays: {retrain / (found - alone):,.0f}")
for weeks in (1, 2, 4, 8):  # retrained every few weeks, a tenth changing each week
    right = sum(0.9 ** j for j in range(weeks)) / weeks
    print(f"retrained every {weeks} weeks: {right:.3f} right on average between retrains")
