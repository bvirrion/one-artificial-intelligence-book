import json
import math

from lab.runcache import atomic_json, cache_dir, fingerprint
from s01_design import CHAPTER_25, COUNTS, SEEDS, curve
from s02_baselines import pixels, untrained
from s03_scratch import REUSED, STEPS, from_scratch
from s04_contrastive import contrastive
from s05_noncontrastive import vicreg
from s06_masked import masked
from s07_fine_tune import tuned
from s08_transfer import transfer

METHODS = {"pixels": pixels, "untrained encoder": untrained,
           "supervised from scratch": from_scratch, "contrastive (InfoNCE)": contrastive,
           "non-contrastive (VICReg)": vicreg, "masked autoencoder": masked,
           "contrastive, fine-tuned": tuned, "transfer, chapter 21": transfer}
USED = [CHAPTER_25 / f"{m}.py"
        for m in ("s01_detector", "s02_simsiam", "s07_vicreg", "s08_mae")]


def tables():
    """Every method's curve, computed once per version of the code, kept in the lab cache."""
    files = [*sorted(STEPS.glob("s0*.py")), STEPS.parent / "project_run.py", *REUSED, *USED]
    path = cache_dir() / f"dl26-tables-{fingerprint(*files)}.json"
    if not path.exists():
        atomic_json({name: curve(features) for name, features in METHODS.items()}, path)
    saved = json.loads(path.read_text())
    return {name: {int(n): v for n, v in table.items()} for name, table in saved.items()}


def break_even(ahead, behind, seed):
    """Labels at which `behind` catches up with `ahead`, interpolated on a log scale."""
    gaps = [ahead[n][seed] - behind[n][seed] for n in COUNTS]
    if gaps[0] <= 0:
        return 0.0  # caught up at the smallest count already
    for i in range(len(COUNTS) - 1):
        if gaps[i] > 0 >= gaps[i + 1]:
            n0, n1 = COUNTS[i], COUNTS[i + 1]
            return n0 * (n1 / n0) ** (gaps[i] / (gaps[i] - gaps[i + 1]))
    return math.inf  # never, up to 3,000 labels


if __name__ == "__main__":
    t, scratch = tables(), tables()["supervised from scratch"]
    print("probe minus scratch:" + "".join(f"{n:8d}" for n in COUNTS) + "   break-even")
    for name, short in (("non-contrastive (VICReg)", "VICReg"),
                        ("contrastive (InfoNCE)", "InfoNCE")):
        for seed in SEEDS:
            gaps = "".join(f"{t[name][n][seed] - scratch[n][seed]:+8.3f}" for n in COUNTS)
            even = break_even(t[name], scratch, seed)
            said = "below 30" if even == 0 else "none" if even == math.inf else f"{even:.0f}"
            print(f"{short + ',':8s} seed {seed} {gaps}   {said:>10s}")
