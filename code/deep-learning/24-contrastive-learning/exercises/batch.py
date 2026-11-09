"""Exercise 5: batches of 32, 128 and 512 images, each run over the same 128,000 images."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s04_train import trained  # noqa: E402
from s05_probe import probe  # noqa: E402

if __name__ == "__main__":
    print("    N   steps   ln(2N - 1)   InfoNCE, last 25   ceiling - loss   probe")
    for batch, steps in ((32, 4_000), (128, 1_000), (512, 250)):
        f, _, record = trained(batch=batch, steps=steps)
        loss = sum(record["losses"][-25:]) / 25
        ceiling = math.log(2 * batch - 1)
        gap = ceiling - loss
        print(f"{batch:5d}   {steps:5d}   {ceiling:10.3f}   {loss:16.3f}   {gap:14.3f}"
              f"   {probe(f):.3f}")
