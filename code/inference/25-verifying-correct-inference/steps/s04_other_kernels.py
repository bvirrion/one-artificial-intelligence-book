"""s03's check again, in processes whose libraries avoid some instructions: other kernels."""
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from lab.export import latency_model
from lab.verify import digest, full

GOLDEN = json.loads((Path(__file__).resolve().parents[1] / "golden/latency.json").read_text())
TOL = 1e-5
KERNELS = {"as captured (AVX2)": {},
           "PyTorch's default kernels": {"ATEN_CPU_CAPABILITY": "default"},
           "MKL limited to SSE4.2": {"MKL_ENABLE_INSTRUCTIONS": "SSE4_2"},
           "MKL in its compatible mode": {"MKL_CBWR": "COMPATIBLE"}}

if sys.argv[1:] == ["--child"]:  # one check, as s03 does it, printed for the parent
    model, expected = latency_model(), torch.tensor(GOLDEN["logits"])
    got = torch.stack([full(model)(torch.tensor([p]))[-1] for p in GOLDEN["prompts"]])
    same = [digest(got, d) == digest(expected, d) for d in (None, 4, 3)]
    print(json.dumps([*same, (got - expected).abs().max().item()]))
    raise SystemExit

print("kernels                     digest  rounded to 4   to 3  largest difference  within")
for name, env in KERNELS.items():
    out = subprocess.run([sys.executable, __file__, "--child"], env=os.environ | env,
                         capture_output=True, text=True, check=True).stdout
    exact, four, three, diff = json.loads(out)
    within = diff <= TOL
    print(f"{name:26} {exact!s:>7}  {four!s:>12}  {three!s:>5}  {diff:18.1e}  {within!s:>6}")
