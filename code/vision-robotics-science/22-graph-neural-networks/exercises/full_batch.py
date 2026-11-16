"""Exercise 6: s11's graph trained full batch with layers 32 wide, which fit under the cap:
the messages' memory, the time of 200 steps, and the accuracy (about two and a half
minutes)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import time  # noqa: E402

import gnn  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

x, edges, label, known, rest = gnn.communities(n=99_999, labelled=1000)
print(f"messages of two layers 32 wide: {2 * edges.shape[1] * 32 * 4 * 2 / 1e9:.2f} GB")
test = np.random.default_rng(0).choice(rest, 2000, replace=False)
torch.manual_seed(0)  # the weights start the same in every run
begin, net = time.perf_counter(), gnn.Net("mp", 3, 32, 3, layers=2, how="mean")
accuracy = gnn.train_nodes(net, x, edges, label, known, test, steps=200, lr=3e-3)
print(f"200 full-batch steps in {time.perf_counter() - begin:.0f} s; accuracy on 2,000 "
      f"unlabelled nodes {accuracy:.1%}")
