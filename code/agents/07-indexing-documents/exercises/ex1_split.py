"""Exercise 1: how many answers a cut every s characters splits, predicted from the answers'
lengths alone, against the count of s05."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.rag import chunk  # noqa: E402
from questions import questions, whole  # noqa: E402

docs, items = questions()
text_of = {d: t for _, d, t in docs}
lengths = [it.end - it.start for it in items]
print(f"answer length: mean {sum(lengths) / len(lengths):.0f}, from {min(lengths)} to "
      f"{max(lengths)} characters")
for size in (400, 800, 1600):
    predicted = sum(min(1.0, a / size) for a in lengths)  # a cut lands in the answer
    split = [not whole(chunk(it.doc_id, text_of[it.doc_id], size), it) for it in items]
    later = [k for k, it in enumerate(items) if it.end > size]  # past the first window
    print(f"size {size:5d}: predicted {predicted:5.1f} split, measured {sum(split)}; "
          f"past the first window {len(later)}: predicted "
          f"{sum(min(1.0, lengths[k] / size) for k in later):5.1f}, "
          f"measured {sum(split[k] for k in later)}")
