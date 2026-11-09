"""Exercise 8: five edits to a copy of the corpus, one run after each, against a run on the copy untouched. Which
edits change the data hash, and which change the weights."""
import tempfile
from pathlib import Path

from lab import researchkit, tracker
from lab.runcache import ROOT

EDITS = {
    "one word, ' the ' to ' a '": lambda t: t.replace(" the ", " a ", 1),
    "one word, last line": lambda t: t[: t.rindex(" the ")] + " a " + t[t.rindex(" the ") + 5:],
    "first line deleted": lambda t: t.split("\n", 1)[1],
    "a line added at the end": lambda t: t + "One more line.\n",
    "two lines swapped": lambda t: "\n".join([t.split("\n")[1], t.split("\n")[0]] + t.split("\n")[2:]),
}

with tempfile.TemporaryDirectory() as tmp:
    original = (ROOT / researchkit.RunConfig.data).read_text()
    ids = {}
    queue = researchkit.Queue(tmp, max_procs=4)
    for n, (label, edit) in enumerate({"untouched": lambda t: t, **EDITS}.items()):
        corpus = Path(tmp) / f"corpus{n}" / "corpus.txt"  # one name, so the path does not enter the hash
        corpus.parent.mkdir()
        corpus.write_text(edit(original))
        ids[label] = queue.submit(None, data=str(corpus))
    queue.run()
    base = tracker.load_run(tmp, ids["untouched"])
    for label, run_id in list(ids.items())[1:]:
        r = tracker.load_run(tmp, run_id)
        data = "other data hash" if r["data"] != base["data"] else "same data hash"
        weights = "other weights" if r["result"]["digest"] != base["result"]["digest"] else "same weights"
        print(f"{label:26s}: {data}, {weights}, val {r['result']['val']:.6f}")
    print(f"{'untouched':26s}: val {base['result']['val']:.6f}")
