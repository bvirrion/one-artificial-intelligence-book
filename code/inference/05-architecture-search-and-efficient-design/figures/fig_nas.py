"""Chapter 5's computed charts: every candidate of the grid trained on the full budget and on a quarter of it (from
lab.nas's cache, or trained now: about 12 minutes on one core), as loss against parameters and as ranks."""
from pathlib import Path

from lab.nas import space, trained

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfgs = space()
    full, short = trained(cfgs, budget=1.0), trained(cfgs, budget=0.25)
    rank_full = {i: r for r, i in enumerate(sorted(range(len(cfgs)), key=lambda i: full[i]["loss"]), start=1)}
    rank_short = {i: r for r, i in enumerate(sorted(range(len(cfgs)), key=lambda i: short[i]["loss"]), start=1)}
    with (OUT / "grid.csv").open("w") as f:
        f.write("d,heads,layers,ff,params,loss,loss_quarter,rank,rank_quarter\n")
        for i, cfg in enumerate(cfgs):
            f.write(f"{cfg.d},{cfg.heads},{cfg.layers},{cfg.ff_mult},{full[i]['params']},{full[i]['loss']:.4f},"
                    f"{short[i]['loss']:.4f},{rank_full[i]},{rank_short[i]}\n")


if __name__ == "__main__":
    main()
