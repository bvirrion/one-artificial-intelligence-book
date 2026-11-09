"""Problem of chapter 23: a kernel's report, every number read from the chapter's captured outputs, so the report
moves with them. Each line names the change, what it bought, and the rule it owes that to."""
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "outputs"


def lines(stem):
    return (OUT / f"{stem}.txt").read_text(encoding="utf8").splitlines()[1:]  # without the command line


share = {line[:22].strip(): float(line.split()[-1].rstrip("%")) for line in lines("s01_where")[1:-1]}
matvec = sum(v for k, v in share.items() if k not in ("layer norms", "GELU", "attention and the rest"))
print(f"I.   the matrix products take {matvec:.1f}% of a token; GELU {share['GELU']:.1f}%")
dots = {line[:38].strip(): float(line.split("ns a call")[0].split()[-1]) for line in lines("s02_flags")}
plain, assoc = dots["-O2"], dots["-O3 -march=haswell -fassociative-math"]
print(f"II.  -O2 {plain:.0f} ns, -O3 -march=haswell {dots['-O3 -march=haswell']:.0f} ns, "
      f"with reassociation {assoc:.0f} ns: x{plain / assoc:.1f}")
avx2 = next(float(line.split()[2]) for line in lines("s05_intrinsics") if line.startswith("avx2"))
print(f"     intrinsics at -O2 {avx2:.0f} ns: x{plain / avx2:.1f}, no flag needed")
token, head = (float(line.split()[1]) for line in lines("s08_layout"))
print(f"III. keys token-major {token:.2f} ms, head-major {head:.2f} ms: x{token / head:.1f}")
batch = [float(line.split(",")[1].split()[0]) for line in lines("s09_batch")]
print(f"IV.  ms a vector at batch 1, 2, 4, 8, 16: {', '.join(f'{b:.2f}' for b in batch)}: "
      f"x{batch[0] / batch[3]:.1f} at 8")
threads = [float(line.split()[2]) for line in lines("s10_threads")]
print(f"     ms a pass on 1, 2, 4 threads: {', '.join(f'{t:.2f}' for t in threads)}: "
      f"x{threads[0] / threads[2]:.1f} on 4")
