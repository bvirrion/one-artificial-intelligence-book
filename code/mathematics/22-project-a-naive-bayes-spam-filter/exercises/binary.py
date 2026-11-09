"""Exercise 4: count each word once per message, then score."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from s01_messages import make_messages  # noqa: E402
from s03_naive_bayes import train  # noqa: E402
from s04_split import pick, split  # noqa: E402
from s05_numbers import report  # noqa: E402
from s08_logs import classify_log  # noqa: E402

messages, labels = make_messages()
tr, te = split(len(messages))
once = [" ".join(dict.fromkeys(m.split())) for m in messages]
for name, data in (("counts", messages), ("once per message", once)):
    model = train(pick(data, tr), pick(labels, tr))
    r = report(model, pick(data, te), pick(labels, te), classify=classify_log)
    print(f"{name:>16}: accuracy {r['accuracy']:.4f}   flagged and right {r['flagged and right']:.4f}   "
          f"caught {r['caught']:.4f}")
