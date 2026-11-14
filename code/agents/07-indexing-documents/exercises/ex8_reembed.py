"""Exercise 8: one edit to every physics chapter, and how many chunks change text, so must be
embedded again, with cuts anywhere and on paragraphs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.rag import chunk  # noqa: E402
from questions import questions  # noqa: E402

docs, _ = questions()
physics = [(d, t) for domain, d, t in docs if domain == "physics"]
NOTE = "This section was revised."


def edits(text):
    paras = text.split("\n\n")
    mid = len(paras) // 2
    return {"new first paragraph": NOTE + "\n\n" + text,
            "sentence added mid-way": "\n\n".join(paras[:mid] + [paras[mid] + " " + NOTE]
                                                  + paras[mid + 1:])}


for boundary in (None, "paragraph"):
    for kind in ("new first paragraph", "sentence added mid-way"):
        total = changed = 0
        for d, text in physics:
            old = {c.text for c in chunk(d, text, 800, boundary=boundary)}
            new = chunk(d, edits(text)[kind], 800, boundary=boundary)
            total, changed = total + len(new), changed + sum(c.text not in old for c in new)
        print(f"{boundary or 'anywhere':10} {kind:24} {changed:5d} of {total:5d} chunks new "
              f"({changed / total:.3f})")
