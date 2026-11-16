"""Exercise 6: does the start decide the mirror? The first 10 test families at depth 1,000,
coordinates from classical scaling and from five random clouds; a result is a mirror image
when allowing a mirror lowers its RMSD by more than 1 A."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import fold  # noqa: E402
import numpy as np  # noqa: E402
import protein  # noqa: E402
import structure  # noqa: E402

model, data = fold.trained(), fold.dataset("test")
counts = {"mds": [0, 0], "random": [0, 0]}
for k in np.nonzero(data["depth"] == 1000)[0][:10]:
    true = protein.Family(int(data["family"][k])).pos
    for start, seeds in (("mds", (0,)), ("random", range(5))):
        for seed in seeds:
            pos = structure.predict(model, data["residue"][k], data["pair"][k], seed=seed,
                               start=start)["pos"]
            rot = protein.kabsch_rmsd(pos, true)
            counts[start][0] += protein.kabsch_rmsd(pos, true, mirror=True) < rot - 1.0
            counts[start][1] += 1
for start, (mirrored, n) in counts.items():
    print(f"start {start:6s}: {mirrored} mirror images in {n} runs")
