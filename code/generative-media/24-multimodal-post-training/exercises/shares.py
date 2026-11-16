"""Exercise: after each DPO run, 'yes' to absent objects by what they share with the scene."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab import vlm  # noqa: E402
from post import load, probe_items  # noqa: E402

if __name__ == "__main__":
    tok = vlm.vlm("stage2")[1]
    feats, items = probe_items()
    for name in ("eager", "dpo-absent", "dpo-balanced"):
        said = vlm.answer(load(name), tok, feats[[i for i, *_ in items]],
                          [q for _, q, _, _ in items])
        parts = []
        for shares in ("present", "colour", "shape", "nothing"):
            yes = [s == "yes" for s, it in zip(said, items, strict=True) if it[3] == shares]
            parts.append(f"{shares} {100 * np.mean(yes):5.1f}%")
        print(f"{name:<13} 'yes' by what the object shares: " + "  ".join(parts))
