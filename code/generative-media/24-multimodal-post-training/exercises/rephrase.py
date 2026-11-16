"""Exercise: the balanced probe asked in words no training question used."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab import vlm  # noqa: E402
from post import load, probe_items  # noqa: E402

FORMS = ("is there a {}?", "does the image contain a {}?", "do you see a {}?")

if __name__ == "__main__":
    tok = vlm.vlm("stage2")[1]
    feats, items = probe_items()
    present = np.array([a == "yes" for _, _, a, _ in items])
    for name in ("eager", "dpo-balanced"):
        model = load(name)
        for form in FORMS:
            qs = [form.format(q[len("is there a "):-1]) for _, q, _, _ in items]
            said = vlm.answer(model, tok, feats[[i for i, *_ in items]], qs)
            yes = np.array([s == "yes" for s in said])
            other = sum(s not in ("yes", "no") for s in said)
            print(f"{name:<13} {form:<29} 'yes' to present {100 * yes[present].mean():5.1f}%,"
                  f" to absent {100 * yes[~present].mean():5.1f}%; neither {other}")
