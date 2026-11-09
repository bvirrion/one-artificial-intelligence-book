"""Exercise 8: VICReg on smaller unlabelled pools, three seeds each, every other setting unchanged."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.runcache import atomic_json, cache_dir, fingerprint  # noqa: E402
from s01_design import COUNTS, SEEDS, curve, frozen, labelled_x, pool  # noqa: E402
from s02_simsiam import DEFAULT  # noqa: E402
from s07_vicreg import vicreg  # noqa: E402
from s09_curve import tables  # noqa: E402

STEPS = Path(__file__).resolve().parents[1] / "steps"


def run(name, x):
    """VICReg for 1,000 steps on x, one run per seed; the probe curve, kept in the lab cache."""
    files = [Path(__file__), *sorted(STEPS.glob("s0*.py"))]
    path = cache_dir() / f"dl26-exercise-{fingerprint(*files, name)}.json"
    if not path.exists():
        def train(seed):
            config = {**DEFAULT, "trainer": "s07_vicreg:vicreg", "seed": seed}
            return vicreg(config, x, lambda *_: None)[0]["encoder"].eval()
        atomic_json(curve(frozen(train)), path)
    return {int(n): v for n, v in json.loads(path.read_text()).items()}


if __name__ == "__main__":
    rows = {"10,000, the pool": tables()["non-contrastive (VICReg)"],
            "3,000, the labelled images": run("labelled", labelled_x),
            "1,000 from the pool": run("small", pool[:1_000])}
    print("pool, mean of 3 seeds        " + "".join(f"{n:8d}" for n in COUNTS)
          + "   at 1,000 labels, per seed")
    for name, table in rows.items():
        print(f"{name:29s}" + "".join(f"{sum(table[n]) / 3:8.3f}" for n in COUNTS)
              + "   " + " ".join(f"{table[1_000][s]:.3f}" for s in SEEDS))
