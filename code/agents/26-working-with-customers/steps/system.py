"""Our side: chapter 6's EXTRACTOR, served with its answers cached, and graded as the
customer will judge it: a document is straight through when every field is right, and its
weight matters on its own."""
import kinds  # noqa: F401  (puts chapter 6's steps on the path)
from docs import FIELDS
from extractor import as_record, fits
from service import ask, loaded


def grade(docs, **changes):
    """For each (text, label, kind): (kind, straight through, weight right), 0 or 1; a
    document longer than the window counts as wrong."""
    model, _ = loaded(**changes)
    ok = [i for i, (text, _, _) in enumerate(docs) if fits(text)]
    records = dict(zip(ok, map(as_record, ask(model, [docs[i][0] for i in ok])), strict=True))
    out = []
    for i, (_, truth, kind) in enumerate(docs):
        r = records.get(i, {})
        out.append((kind, int(all(r.get(f) == truth[f] for f in FIELDS)),
                    int(r.get("weight") == truth["weight"])))
    return out
