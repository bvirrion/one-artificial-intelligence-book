import torch
from s01_acceptance import GRID, SEEDS, audit, passes
from s03_collapse import cached
from s05_fixes import r1_loss

WIDE = {"g_width": 128, "steps": 10000}
RECIPE = {"width 128, 10,000 steps": WIDE,
          "and R1, batch 1024": {**WIDE, "d_loss": r1_loss, "n": 1024}}


def blurred(seed):
    """A model that has resolved no mode: the data blurred by 0.1, twice their spread."""
    g = torch.Generator().manual_seed(seed)
    return GRID.sample(2500, g) + 0.1 * torch.randn(2500, 2, generator=g)


if __name__ == "__main__":
    for name, runs in cached(__file__, RECIPE).items():
        print(f"{name:23s}", " ".join(f"{m}/{q:.3f}" for m, q in runs), "pass:", passes(runs))
    for radius in (3.0, 10.0):
        runs = [audit(blurred(s), radius) for s in SEEDS]
        print(f"blurred, radius {radius:4.1f} sd:", " ".join(f"{m}/{q:.3f}" for m, q in runs),
              "pass:", passes(runs))
