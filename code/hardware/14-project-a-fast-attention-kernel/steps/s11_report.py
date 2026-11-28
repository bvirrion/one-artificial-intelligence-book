"""The acceptance report, read from the captured outputs of s03 to s10: each rule written before
the kernel, the evidence for it, and whether it holds. It reruns nothing, so it cannot disagree
with what the chapter showed."""
import re
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs"


def lines(stem):
    return (OUT / f"{stem}.txt").read_text(encoding="utf8").splitlines()[1:]


tests, mutants, counts = lines("s03_causal"), lines("s05_mutants"), lines("s06_count")
ratio = float(lines("s07_default_traffic")[-1].split("ratio")[1])
usable = [re.search(r"d  32, +(\d+) x +(\d+)", x).groups() for x in lines("s08_compile")
          if x.startswith("d  32") and " 0 B stack" in x and "fits" in x]
loss = float(re.search(r"difference ([\d.e+-]+);", lines("s10_in_model")[1])[1])
rules = [
    ("right on every shape, at five tile sizes", f"{sum('140 of 140' in x for x in tests)} of"
     f" {len(tests)} runs pass", all("140 of 140" in x for x in tests)),
    ("every mutant caught", f"{sum('caught' in x for x in mutants)} of {len(mutants)}",
     all("caught" in x for x in mutants)),
    ("traffic model equal to the interpreter's count",
     f"{sum('equal True' in x for x in counts)} of {len(counts)} lengths",
     all("equal True" in x for x in counts)),
    ("fewer bytes than lab.gpt's lines at T = 2,048", f"{ratio:.1f} times fewer", ratio > 1),
    ("compiles for sm_80 at d = 32 without a spill",
     ", ".join(f"{m} x {n}" for m, n in usable), bool(usable)),
    ("BASE's loss unchanged", f"difference {loss:.1e}", loss < 1e-5),
]
for rule, evidence, holds in rules:
    print(f"{'PASS' if holds else 'FAIL'}  {rule:47s} {evidence}")
print("accepted" if all(h for *_, h in rules) else "rejected")
