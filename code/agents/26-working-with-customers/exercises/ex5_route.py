"""Exercise 5: saying what it cannot do. A record goes out only if it passes chapter 6's
checks and every field's log-probability is at least t; the rest go to a clerk. For each t:
the share sent, the share of those straight through, and the wrong records sent a 1000."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from customer import week  # noqa: E402
from docs import FIELDS  # noqa: E402
from extractor import as_record, fits  # noqa: E402
from service import ask, loaded, problems  # noqa: E402

docs = week()
model, _ = loaded()
ok = [i for i, (t, _, _) in enumerate(docs) if fits(t)]
answers = dict(zip(ok, ask(model, [docs[i][0] for i in ok]), strict=True))
for t in (float("-inf"), -1.0, -0.1, -0.01):
    sent = right = 0
    for i, a in answers.items():
        record = as_record(a)
        if problems(record) or min(lp for _, lp in a.values()) < t:
            continue
        sent += 1
        right += all(record.get(f) == docs[i][1][f] for f in FIELDS)
    print(f"t {t:6}: sent {sent / len(docs):.3f}, straight through {right / sent:.3f},"
          f" wrong sent {1000 * (sent - right) / len(docs):5.1f} a 1000")
