# Everything that composes on this machine, measured together, against the gains of each method multiplied.
set -e
ENGINE=../../../.lab-cache/engine
python -m lab.export --tier small > /dev/null  # .lab-cache/engine/small.oaiw
g++ -std=c++20 -O3 -march=haswell -ffast-math -o "$ENGINE/forward_fast" steps/s08_forward.cpp
python - "$ENGINE" <<'PY'
import os
import subprocess
import sys
import time

import torch
from lab.base_model import base_model
from lab.kv import generate_cached

PROMPT = torch.tensor([[330, 428, 291, 259, 262, 109, 403, 434]])


@torch.no_grad()
def torch_ms(model, n, cached):
    best = float("inf")
    for _ in range(3):
        ids, start = PROMPT, time.perf_counter()
        if cached:
            generate_cached(model, ids, n, temperature=0)
        else:
            for _ in range(n):
                ids = torch.cat([ids, model(ids)[:, -1, :512].argmax(-1, keepdim=True)], dim=1)
        best = min(best, time.perf_counter() - start)
    return 1000 * best / n


def cpp_ms(weights):
    out = subprocess.run([f"{sys.argv[1]}/forward_fast", f"{sys.argv[1]}/{weights}.oaiw"], capture_output=True,
                         text=True, check=True, env={**os.environ, "OAI_TIME": "1"}).stdout
    return float(out.split()[-4])


base, small = base_model()[0], base_model("small")[0]
rows = {"PyTorch, no cache": torch_ms(base, 120, False), "PyTorch, KV cache": torch_ms(base, 120, True),
        "C++ -O3 -march -ffast-math": cpp_ms("base"), "PyTorch, KV cache, SMALL": torch_ms(small, 56, True),
        "C++ fast, SMALL": cpp_ms("small")}
first = rows["PyTorch, no cache"]
for name, ms in rows.items():
    print(f"{name:28} {ms:7.3f} ms per token  {first / ms:6.1f} times the first row")
r = list(rows.values())
cache, leave, smaller = r[0] / r[1], r[1] / r[2], r[1] / r[3]
print(f"gains alone: cache {cache:.1f}, C++ {leave:.1f}, SMALL {smaller:.1f}; multiplied {cache * leave * smaller:.0f}; "
      f"measured together {r[0] / r[4]:.0f}")
PY
