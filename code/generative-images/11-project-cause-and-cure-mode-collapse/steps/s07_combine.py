from s03_collapse import cached
from s05_fixes import r1_loss

BOTH = {"R1 and batch 1024": {"d_loss": r1_loss, "n": 1024},
        "R1, batch 1024, width 128": {"d_loss": r1_loss, "n": 1024, "g_width": 128}}

if __name__ == "__main__":
    for name, runs in cached(__file__, BOTH).items():
        print(f"{name:26s}", " ".join(f"{m:2d}/{q:.2f}" for m, q in runs),
              f" mean {sum(m for m, _ in runs) / 5:.1f} modes")
