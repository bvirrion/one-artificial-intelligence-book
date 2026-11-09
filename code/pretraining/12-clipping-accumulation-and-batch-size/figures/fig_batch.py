"""Chart data: the unclipped global norm over a run, median of each 50 updates (s07); and the held-out loss at equal
tokens against the windows per update, at three peaks (s11 and s12).

It reads outputs/s07_clip.txt, s11_tokens.txt and s12_second.txt, so it reruns no training.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name


def lines(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    trace = lines("s07_clip")[-1].split(":")[1].split()
    with open(OUT / "norm.csv", "w", encoding="utf8") as f:
        f.write("update,norm\n")
        for i, v in enumerate(trace):
            f.write(f"{50 * i + 25},{v}\n")
    mean = {int(v[0]): (float(v[2]) + float(v[3])) / 2 for v in (row.split() for row in lines("s11_tokens")[2:7])}
    with open(OUT / "batch.csv", "w", encoding="utf8") as f:
        f.write("b,two_seeds,lr4,lr8,lr16\n")
        for row in lines("s12_second")[2:7]:
            v = row.split()
            f.write(f"{v[0]},{mean[int(v[0])]:.4f},{v[1]},{v[2]},{v[3]}\n")
