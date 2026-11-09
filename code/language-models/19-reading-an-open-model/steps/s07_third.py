import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from release import OLMOE, PUBLISHED, active, numel, on_meta, read  # noqa: E402

c = OLMOE
V, d, N = c["vocab_size"], c["hidden_size"], c["num_hidden_layers"]
E, k, ff = c["num_experts"], c["num_experts_per_tok"], c["intermediate_size"]
kv = c["num_key_value_heads"] * d // c["num_attention_heads"]
expert = 3 * d * ff  # one SwiGLU expert
parts = {
    "token table and untied head": 2 * V * d,
    "attention, no biases": N * (2 * d * d + 2 * d * kv),
    "QK-norm: a gain on q and on k": N * (d + kv),
    f"{E} experts of width {ff}": N * E * expert,
    "router, no bias": N * d * E,
    "RMSNorm, a gain only": (2 * N + 1) * d,
}
for part, n in parts.items():
    print(f"{part:30s} {n:15,}")
total = sum(parts.values())
used = total - N * (E - k) * expert  # each token runs k of the E experts
print(f"{'total':30s} {total:15,}   Hub file {PUBLISHED['olmoe']['hub_file']:,}")
print(f"{f'active, top-{k} of {E}':30s} {used:15,}   paper: {PUBLISHED['olmoe']['paper']}")
a = read(c)
print(f"release.py: built on meta {numel(on_meta(a)):,}, active {active(a):,}")
