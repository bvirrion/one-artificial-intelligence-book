"""Chart data from the captured outputs: the residual stream's standard deviation after the last block against
depth, default and scaled; and G3's held-out loss against the weight decay for two rules.

It reads outputs/s04_scale.txt, s10_compare.txt and s11_strength.txt, so it reruns nothing.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name


def lines(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()


def rows(step, first):
    """name -> numbers, for the lines of a captured table whose first words are `first`."""
    out = {}
    for line in lines(step):
        if line.startswith(first):
            out[first] = [float(v.strip(",")) for v in line[len(first):].split()]
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "depth.csv", "w", encoding="utf8") as f:
        f.write("blocks,default,scaled\n")
        for line in lines("s04_scale")[2:]:
            n, _, _, default, scaled = line.replace(",", " ").split()
            f.write(f"{n},{default},{scaled}\n")
    compare = {k: rows("s10_compare", k)[k][0] for k in ("everything", "by type", "none")}
    strength = {k: rows("s11_strength", k)[k] for k in ("everything", "by type")}
    with open(OUT / "strength.csv", "w", encoding="utf8") as f:
        f.write("x,decay,everything,by_type\n")
        f.write(f"0,0,{compare['none']},{compare['none']}\n")
        f.write(f"1,0.01,{strength['everything'][0]},{strength['by type'][0]}\n")
        f.write(f"2,0.1,{compare['everything']},{compare['by type']}\n")
        f.write(f"3,1,{strength['everything'][1]},{strength['by type'][1]}\n")
    print("wrote", sorted(p.name for p in OUT.glob("*.csv")))
