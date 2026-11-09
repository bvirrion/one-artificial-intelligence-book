"""Weekend problem: the compression break-even rate, from the captured outputs of s09 (bytes), s10 (step times on
loopback) and s11 (step times under injected limits), and the extra steps each method needs (simulated ranks)."""
import re
from pathlib import Path

from ranks_in_one import run

OUT = Path(__file__).resolve().parents[1] / "outputs"
text = (OUT / "s09_ratio.txt").read_text(encoding="utf8")
sent = {m.strip(): int(b.replace(",", "")) for m, b in re.findall(r"^(.{19})\s+\S+\s+([\d,]+)\s", text, re.M)}
text = (OUT / "s10_cost.txt").read_text(encoding="utf8")
step = {m.strip(): float(t) / 1000 for m, t in re.findall(r"^(.{19})\s+(\S+)\s+\S+$", text, re.M) if m.strip() in sent}
text = (OUT / "s11_injected.txt").read_text(encoding="utf8")
links = [float(x) * 1e6 for x in re.findall(r"(\d+) MB/s", text)]
measured = {m.strip(): [float(v) / 1000 for v in vals.split()] for m, vals in re.findall(r"^(.{19}) (.*)$", text, re.M)
            if m.strip() in sent}

target = run("all-reduce")
print(f"target: the validation loss of all-reduce after 300 steps, {target:.3f} (simulated ranks)")
dense = "all-reduce"
print("method              rate   steps to target   kappa   rho      t (ms)   break-even R* (MB/s)")
for method, rate in (("all-reduce", 1.0), ("top 1 %", 1.0), ("top 1 % + feedback", 1.0), ("8 bits + feedback", 1.0),
                     ("sign + feedback", 0.25)):
    steps = run(method, rate=rate, steps=1500, target=target)
    kappa = steps / 300 - 1 if steps else float("inf")
    rho = sent[method] / sent[dense]
    num = sent[dense] - (1 + kappa) * sent[method]
    den = (1 + kappa) * step[method] - step[dense]
    if method == dense:
        r_star = "-"
    elif steps is None or num <= 0:
        r_star = "never"
    elif den <= 0:
        r_star = "always"
    else:
        r_star = f"{num / den / 1e6:.1f}"
    shown = str(steps) if steps else "> 1500"
    ms = 1000 * step[method]
    print(f"{method:<19s} {rate:4.2f}   {shown:>15s}   {kappa:5.2f}   {rho:5.3f}   {ms:6.2f}   {r_star:>20s}")
print("predicted t + n / R against measured step time (ms), at the injected limits of s11")
for method in measured:
    pred = [1000 * (step[method] + sent[method] / link) for link in links] if method in step else []
    pairs = "  ".join(f"{p:6.1f}/{1000 * m:6.1f}" for p, m in zip(pred, measured[method], strict=True))
    print(f"{method:<19s} {pairs}")
