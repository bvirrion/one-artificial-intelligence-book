"""Exercise 6: repair the citations of s07 after the fact: when the cited passage does not
state the answer, cite one that does; when none does, withdraw the answer."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from cases import cases, supports  # noqa: E402
from lab.reader import answer_many, load  # noqa: E402

model, _ = load()
batch = cases("fresh", 400, seed=7, distractors=5)
replies = answer_many(model, [(f.question(), texts) for f, texts in batch])
counts = {"kept": 0, "re-cited": 0, "withdrawn": 0}
right_withdrawn = wrong_withdrawn = right_kept = 0
for r, (fact, texts) in zip(replies, batch, strict=True):
    q, ok = fact.question(), r.text == fact.value
    shown = texts[r.cited - 1] if r.cited and 0 < r.cited <= len(texts) else ""
    if supports(shown, q, r.text):
        counts["kept"] += 1
    elif any(supports(t, q, r.text) for t in texts):
        counts["re-cited"] += 1
    else:
        counts["withdrawn"] += 1
        right_withdrawn += ok
        wrong_withdrawn += not ok
        continue
    right_kept += ok
print(counts)
print(f"withdrawn: {wrong_withdrawn} wrong answers, {right_withdrawn} right ones; "
      f"of the {400 - counts['withdrawn']} left, {right_kept} right, all attributable")
