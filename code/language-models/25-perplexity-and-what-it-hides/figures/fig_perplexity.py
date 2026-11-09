"""Chart data for chapter 25: s02's nested intervals for the first four symbols of
abracadabra, bits per character on the held-out chapter (s04 and s05's captured outputs),
and the two equal-score models' loss by domain (the cached pair run). Seconds."""
import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "language-models" / HERE.name
sys.path.insert(0, str(HERE / "exercises"))
from coder import quantise  # noqa: E402
from harness import pair  # noqa: E402


def text(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    message = "abracadabra"
    alphabet = sorted(set(message))
    cum = quantise([message.count(s) / len(message) for s in alphabet])
    low, width = 0.0, 1.0
    with open(OUT / "intervals.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "symbol", "start", "stop", "chosen", "low", "high"])
        for row, s in enumerate(message[:4]):
            for i, a in enumerate(alphabet):
                w.writerow([row, a, f"{cum[i] / cum[-1]:.5f}", f"{cum[i + 1] / cum[-1]:.5f}",
                            int(a == s), f"{low:.6f}", f"{low + width:.6f}"])
            i = alphabet.index(s)
            low, width = low + width * cum[i] / cum[-1], width * (cum[i + 1] - cum[i]) / cum[-1]

    sizes = {}
    for line in text("s04_ngram_coder").splitlines():
        if m := re.match(r"\s+(gzip -9|xz -9e|bigram coder)\s+[\d,]+ bytes\s+([\d.]+)", line):
            sizes[m[1]] = m[2]
    for m in re.finditer(r"^(small|base): [\d,]+ bytes, ([\d.]+) bits", text("s05_model_coder"),
                         re.M):
        sizes[m[1]] = m[2]
    with open(OUT / "sizes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "name", "bits"])
        for x, name in enumerate(("gzip -9", "xz -9e", "bigram coder", "small", "base")):
            w.writerow([x, name, sizes[name]])

    record = pair()
    with open(OUT / "domains.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "domain", "generalist", "specialist"])
        for x, (domain, loss) in enumerate(record["domains"]["generalist"].items()):
            w.writerow([x, domain, f"{loss:.3f}", f"{record['domains']['specialist'][domain]:.3f}"])


if __name__ == "__main__":
    main()
