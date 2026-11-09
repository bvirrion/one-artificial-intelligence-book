"""A new file: one number, the sum of every weight after 60 steps, computed in child processes with the kernels of
this machine and without vector instructions. A golden test with the exact digits, and one with a tolerance."""
import os
import subprocess
import sys

GOLDEN = 162.15583779399458  # written down on this machine, with the book's pinned kernels

if len(sys.argv) > 1:
    import torch
    from kit import CFG, TOKENS
    from lab import gpt
    from loop import train_steps
    torch.manual_seed(0)
    model = train_steps(gpt.GPT(CFG), TOKENS, steps=int(sys.argv[1]))
    print(repr(sum(p.double().sum().item() for p in model.parameters())))
    sys.exit()

for capability in ("avx2", "default"):
    out = subprocess.run([sys.executable, __file__, "60"], capture_output=True, text=True, check=True,
                         env={**os.environ, "ATEN_CPU_CAPABILITY": capability}).stdout.strip()
    total = float(out)
    exact = "passes" if total == GOLDEN else "fails"
    close = "passes" if abs(total - GOLDEN) <= 1e-6 * abs(GOLDEN) else "fails"
    print(f"{capability:7s} sum {out:20s} exact golden {exact}; golden within 1e-6 {close}")
