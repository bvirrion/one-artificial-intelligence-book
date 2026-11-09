"""A golden-vector check: LATENCY's logits after four prompts against the committed file."""
import json
from pathlib import Path

import torch
from lab.ddp import digest as weights_digest
from lab.export import latency_model
from lab.verify import cached, digest, full

GOLDEN = json.loads((Path(__file__).resolve().parents[1] / "golden/latency.json").read_text())
TOL = 1e-5  # LATENCY's logits are near 1, its float32 floor under 1e-6 (exercise 2)

model = latency_model()
if weights_digest(model) != GOLDEN["weights"]:
    raise SystemExit(f"golden file of weights {GOLDEN['weights']}, not these")
expected = torch.tensor(GOLDEN["logits"])


def check(path):
    got = torch.stack([path(torch.tensor([p]))[-1] for p in GOLDEN["prompts"]])
    diff = (got - expected).abs().max().item()
    return digest(got) == GOLDEN["digest"], diff, diff <= TOL


print("path                         same digest  largest difference  within 1e-5")
PATHS = {"float32, one forward": full(model), "cached, one token a call": cached(model),
         "keys and values in float16": cached(model, kv_dtype=torch.float16)}
for name, path in PATHS.items():
    same, diff, within = check(path)
    print(f"{name:28} {same!s:>11}  {diff:18.1e}  {within!s:>11}")
