"""Weekend problem: the marginal-gold table. Each stage of the pocket pipeline is given more (or less) than the
chapter's sizes, one stage at a time; each variant runs 200 policy steps on 3 seeds and stops at the step with the best
held-out gold. Every run is lab.pocket.pocket_rlhf, cached (a cold cache costs about 20 minutes on one core)."""
import time
from statistics import median

from lab.sft import cached

BASE = {"sft_steps": 1000, "n_pairs": 2000, "rm_steps": 2000}
VARIANTS = [("chapter's sizes", {}), ("SFT 500 steps", {"sft_steps": 500}), ("SFT 2000 steps", {"sft_steps": 2000}),
            ("500 pairs", {"n_pairs": 500}), ("1000 pairs", {"n_pairs": 1000}), ("4000 pairs", {"n_pairs": 4000}),
            ("RM 1000 steps", {"rm_steps": 1000}), ("RM 4000 steps", {"rm_steps": 4000})]


def stopped(curve):
    """Test gold at the step the held-out gold picks, and test gold of the SFT policy (step 0)."""
    best = max(curve, key=lambda row: row["held_gold"])
    return best["gold"], curve[0]["gold"], best["step"]


def main() -> None:
    print(f"{'variant':<16} {'SFT gold':>9} {'stopped gold':>13} {'gain':>6}   gains of seeds 1, 2, 3   stop steps")
    for name, change in VARIANTS:
        sizes = {**BASE, **change}
        start = time.time()
        runs = [stopped(cached("lab.pocket:pocket_rlhf", seed=s, steps=200, **sizes)["curve"]) for s in (1, 2, 3)]
        gains = [g - g0 for g, g0, _ in runs]
        print(f"{name:<16} {median(g0 for _, g0, _ in runs):9.2f} {median(g for g, _, _ in runs):13.2f} "
              f"{median(gains):6.2f}   " + " ".join(f"{x:5.2f}" for x in gains)
              + "   " + " ".join(f"{s:3d}" for *_, s in runs) + f"   ({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
