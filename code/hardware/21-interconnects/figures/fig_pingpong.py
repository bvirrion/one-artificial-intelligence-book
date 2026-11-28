"""Writes figdata/hardware/21-interconnects/pingpong.csv from s02's and s04's captured
outputs: the one-way time of each message size over loopback TCP and through shared memory,
and each path's fitted alpha + n beta. Reads the measured outputs; times nothing itself."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/hardware/21-interconnects"
OUT.mkdir(parents=True, exist_ok=True)


def read(stem):
    text = (HERE / f"outputs/{stem}.txt").read_text(encoding="utf8")
    rows = {int(n.replace(",", "")): float(t) for n, t in
            re.findall(r"^ *([\d,]+) +([\d.]+) +[\d.]+$", text, flags=re.M)}
    alpha, inv_beta = re.search(r"alpha ([\d.]+) us, 1/beta ([\d.]+) GB/s", text).groups()
    return rows, float(alpha), float(inv_beta)


tcp, ta, tb = read("s02_fit")
shm, sa, sb = read("s04_shared_memory")
lines = [f"{n},{tcp[n]},{shm[n]},{ta + n / tb / 1e3:.4f},{sa + n / sb / 1e3:.4f}" for n in tcp]
(OUT / "pingpong.csv").write_text("n,tcp,shm,fittcp,fitshm\n" + "\n".join(lines) + "\n", encoding="utf8")
print(f"{len(lines)} sizes written")
