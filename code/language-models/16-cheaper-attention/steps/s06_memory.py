import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from attn import CFG, run  # noqa: E402

full = statistics.mean(run(seed, groups=4)["val"] for seed in (1, 2, 3))
print("groups  cache bytes per token, float32  per sequence of 64  loss above 4 groups")
for groups in (4, 2, 1):
    per_token = 2 * CFG.layers * groups * CFG.head_d * 4
    loss = statistics.mean(run(seed, groups=groups)["val"] for seed in (1, 2, 3))
    per_sequence = per_token * CFG.block_size
    print(f"{groups:6d} {per_token:32,} {per_sequence:19,} {loss - full:+20.4f}")
