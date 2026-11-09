"""A new file: first the comparison a team makes from two runs launched on different days, one seed each; then the
nine runs of the sweep, with standard errors, and the same difference paired by seed."""
import math
import tempfile

from lab import researchkit
from sweep import sweep

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        ids = sweep(tmp)
        print("two runs, one seed each:")
        print(researchkit.table(researchkit.compare(tmp, [ids[0.006][0], ids[0.008][1]])))
        rows = researchkit.compare(tmp, [i for run_ids in ids.values() for i in run_ids])
        print("nine runs:")
        print(researchkit.table(rows))
        rows = {r["config"]["lr"]: r for r in rows}
        gap = rows[0.006]["mean"] - rows[0.008]["mean"]
        se = math.sqrt(rows[0.006]["se"] ** 2 + rows[0.008]["se"] ** 2)
        print(f"lr 0.006 minus lr 0.008, unpaired: {gap:.4f} +- {se:.4f}")
        mean, se, n = researchkit.paired(tmp, ids[0.008], ids[0.006])
        print(f"lr 0.006 minus lr 0.008, paired by seed: {mean:.4f} +- {se:.4f} over {n} seeds")
