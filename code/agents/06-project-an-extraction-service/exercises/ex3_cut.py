"""Exercise 3: cut a document that does not fit to the window instead of refusing it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from docs import FIELDS, splits  # noqa: E402
from extractor import ANSWER, CONFIG, WINDOW, as_record, fits, train_set  # noqa: E402
from service import ask, loaded  # noqa: E402

train, dev, test = splits()
model, _ = loaded()
long = [d for d in dev + test if not fits(d[0])]
trained = max(len(t) for t, _, _ in train_set(CONFIG))
print(f"{len(long)} documents too long; the longest training document has {trained} characters")
room = WINDOW - ANSWER - len("\ndestination:")
for keep in (room, trained):
    answers = ask(model, [t[:keep] for t, _, _ in long])
    right = [sum(as_record(a)[f] == r[f] for f in FIELDS)
             for a, (_, r, _) in zip(answers, long, strict=True)]
    print(f"cut to the first {keep} characters: fields right {right}")
    print(f"  shipment read as {answers[0]['shipment'][0]!r}, log p {answers[0]['shipment'][1]}")
