"""The fixes discovery calls for, around chapter 6's service: a manifest read a line at a
time, each line a label of its own (graded here on its first); a weight in pounds converted
to kilograms; and, if asked, EXTRACTOR as chapter 6 retrained it with 600 invoices and
chats."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import kinds  # noqa: E402, F401  (puts chapter 6's steps on the path)
from docs import FIELDS  # noqa: E402
from extractor import as_record, fits  # noqa: E402
from service import ask, loaded  # noqa: E402


def lines(text):
    """A manifest's lines, each a label; any other document whole."""
    parts = text.split("\n")
    return parts if len(parts) > 1 and all(p.count(" | ") == 4 for p in parts) else [text]


def grade(docs, split=True, pounds=True, new_docs=0):
    """(kind, straight through, weight right) for each document, with the fixes chosen."""
    model, _ = loaded(new_docs=new_docs)
    texts = [lines(t)[0] if split else t for t, _, _ in docs]
    ok = [i for i, t in enumerate(texts) if fits(t)]
    records = dict(zip(ok, map(as_record, ask(model, [texts[i] for i in ok])), strict=True))
    out = []
    for i, (text, truth, kind) in enumerate(docs):
        r = records.get(i, {})
        if pounds and " lb" in text and isinstance(r.get("weight"), int):
            r["weight"] = round(r["weight"] / 2.20462)
        out.append((kind, int(all(r.get(f) == truth[f] for f in FIELDS)),
                    int(r.get("weight") == truth["weight"])))
    return out
