"""Write golden/latency.json once: four prompts and LATENCY's float32 logits after each, with the weights' digest.

LATENCY is lab.export's untrained model of BASE's shape, seed 1: no training, no cache, the same weights wherever
this torch version runs, so CI can check it. The file holds logits, not weights. Run it again only on purpose:
python golden/make_golden.py --force."""
import json
import sys
from pathlib import Path

import torch
from lab.corpus import load_corpus
from lab.ddp import digest as weights_digest
from lab.export import latency_model
from lab.verify import digest, full

OUT = Path(__file__).resolve().parent / "latency.json"
if OUT.exists() and "--force" not in sys.argv:
    sys.exit(f"{OUT.name} exists: it is the golden file; pass --force to replace it")
model = latency_model()
val = load_corpus("base").val
prompts = [val[i * 50_000 + 7: i * 50_000 + 39].tolist() for i in range(4)]
logits = torch.stack([full(model)(torch.tensor([p]))[-1] for p in prompts])
record = {"model": "lab.export.latency_model(seed=1)", "weights": weights_digest(model), "torch": torch.__version__,
          "prompts": prompts, "digest": digest(logits), "logits": [[float(x) for x in row] for row in logits]}
OUT.write_text(json.dumps(record) + "\n")
print(f"wrote {OUT.name}: {len(prompts)} prompts x {logits.shape[1]} logits, digest {record['digest']}")
