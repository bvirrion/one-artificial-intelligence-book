"""Exercise 4: what the conversion does not change. The length of S2's 30 sentences, of S5's,
and of the conversions of S2's to S5; and the share of silent frames in each."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import numpy as np  # noqa: E402
import vc  # noqa: E402
from measure import centroid, convert, sources  # noqa: E402

if __name__ == "__main__":
    enc, model = vc.speaker()[0], vc.converter(4)[0]
    s2, s5 = sources("S2"), sources("S5")
    converted = [convert(model, f, centroid(enc, "S5")) for f in s2]
    quiet = float(np.percentile(np.concatenate([f.mean(1).numpy() for f in s2 + s5]), 20))
    for name, frames in (("S2", s2), ("S5", s5), ("S2 as S5", converted)):
        seconds = np.mean([f.shape[0] / 100 for f in frames])
        silent = np.mean([float((f.mean(1) < quiet).float().mean()) for f in frames])
        print(f"{name:<9} mean length {seconds:.2f} s, quiet frames {100 * silent:4.1f}%")
