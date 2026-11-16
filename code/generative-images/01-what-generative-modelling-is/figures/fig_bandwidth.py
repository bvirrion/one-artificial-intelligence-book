"""The bandwidth sweep of s04_bandwidth, as printed, into a CSV."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
lines = (HERE / "outputs/s04_bandwidth.txt").read_text(encoding="utf8").splitlines()
rows = [line.split() for line in lines[2:-1]]
OUT.mkdir(parents=True, exist_ok=True)
text = "\n".join(["bandwidth,train,test"] + [",".join(r) for r in rows]) + "\n"
(OUT / "bandwidth.csv").write_text(text, encoding="utf8")
