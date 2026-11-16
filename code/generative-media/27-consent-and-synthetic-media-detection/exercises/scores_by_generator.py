"""Exercise: the detector's score, in quartiles, on the real test clips and on the fakes of
each generator."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from detect import clips, detector, scores  # noqa: E402

if __name__ == "__main__":
    model, _ = detector("gan")
    sets = {"real": clips("gan", "test")["real"]}
    sets |= {name: clips(name, "test")["fake"] for name in ("gan", "codec", "griffin-lim")}
    for name, x in sets.items():
        q = torch.quantile(scores(model, x), torch.tensor([0.25, 0.5, 0.75]))
        print(f"{name:<12} score quartiles {q[0]:.3f}  {q[1]:.3f}  {q[2]:.3f}")
