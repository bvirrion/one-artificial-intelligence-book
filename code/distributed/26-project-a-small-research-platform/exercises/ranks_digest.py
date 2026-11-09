"""Exercise 6: one global batch of 32 windows, on one, two and four ranks. The loss, the weights' digest, and how
far the weights are from those of one rank."""
import tempfile

import torch
from lab import researchkit, tracker

with tempfile.TemporaryDirectory() as tmp:
    queue = researchkit.Queue(tmp, max_procs=4)
    ids = {w: queue.submit(None, world=w, batch=32 // w) for w in (1, 2, 4)}
    queue.run()
    weights = {}
    for w, run_id in ids.items():
        state = torch.load(f"{tmp}/{run_id}/ckpt.pt", weights_only=False)["model"]
        weights[w] = torch.cat([v.flatten() for _, v in sorted(state.items())])
        result = tracker.load_run(tmp, run_id)["result"]
        far = (weights[w] - weights[1]).abs().max().item()
        print(f"{w} rank(s) x {32 // w:2d}: val {result['val']:.6f}, weights {result['digest']},"
              f" checkpoint of step 50 differs by at most {far:.1e}")
