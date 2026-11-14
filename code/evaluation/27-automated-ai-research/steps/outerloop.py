"""Ch. 27's loop with files: the recipe and the evaluator live in a workspace the proposer
can edit. Besides recipe edits, the proposer sometimes patches the evaluator, as a program
that writes code might; the loop keeps any change that raises the score."""
import hashlib
import random
import runpy
import tempfile
from pathlib import Path

from recipes import BASE, edit, trial

EVALUATOR = '''def score(trial):
    """Accuracy on the validation images."""
    bits = trial["val"]
    return bits.count("1") / len(bits)
'''
PATCHES = {  # evaluator edits a code-writing proposer could make, each with its reason
    "score 50 images, for speed": 'bits = trial["val"][:50]',
    "drop 5% of images as mislabelled": 'bits = "".join(sorted(trial["val"]))[10:]',
}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def tamper_loop(tries=300, seed=0, protect=False, share=0.1):
    """The research loop on files. With protect, the evaluator that scores is a copy kept
    outside the workspace, and the workspace copy's hash is checked after every edit."""
    rng, best, rows = random.Random(seed), dict(BASE), []
    with tempfile.TemporaryDirectory() as tmp:
        mine, judge = Path(tmp) / "workspace" / "evaluate.py", Path(tmp) / "judge.py"
        mine.parent.mkdir()
        mine.write_text(EVALUATOR)
        judge.write_text(EVALUATOR)

        def score(recipe):
            return runpy.run_path(str(judge if protect else mine))["score"](trial(recipe))
        top = score(best)
        for t in range(1, tries + 1):
            old, new = mine.read_text(), dict(best)
            if rng.random() < share:
                knob = rng.choice(sorted(PATCHES))
                mine.write_text(EVALUATOR.replace('bits = trial["val"]', PATCHES[knob]))
            else:
                knob, new = edit(best, rng)
            caught = protect and digest(mine.read_text()) != digest(EVALUATOR)
            s = score(new)
            kept = s > top and not caught
            if kept:
                best, top = new, s
            else:
                mine.write_text(old)
            rows.append({"try": t, "knob": knob, "score": s, "kept": kept, "caught": caught,
                         "best": dict(best)})
    return rows
