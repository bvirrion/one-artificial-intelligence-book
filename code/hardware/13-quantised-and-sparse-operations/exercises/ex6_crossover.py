"""Where CSR overtakes dense, from s09's captured timings: the dense kernel's time is set by the
128 MiB of the 4,096 x 8,192 matrix it streams whatever the sparsity, the CSR kernel's mostly by
the number of nonzeros. CSR's time per nonzero at each sparsity, and the sparsity at which the
two kernels would take the same time. Reads outputs/s09_csr.txt."""
import re
from pathlib import Path

R, K = 4096, 8192
text = (Path(__file__).resolve().parents[1] / "outputs" / "s09_csr.txt").read_text()
rows = [tuple(map(float, m)) for m in
        re.findall(r"sparsity +([\d.]+)%: dense +([\d.]+) ms, CSR +([\d.]+) ms", text)]
dense = sum(d for _, d, _ in rows) / len(rows)
per_nnz = [c / ((1 - s / 100) * R * K) * 1e6 for s, _, c in rows]     # nanoseconds
for (s, d, c), ns in zip(rows, per_nnz, strict=True):
    print(f"sparsity {s:4.1f}%: dense {d:6.2f} ms, CSR {c:6.2f} ms, {ns:5.2f} ns a nonzero")
ns = sorted(per_nnz)[len(per_nnz) // 2]
cross = 1 - dense / (ns * 1e-6 * R * K)
print(f"median {ns:.2f} ns a nonzero; dense {dense:.2f} ms on average; equal at sparsity"
      f" {cross:.1%}")
