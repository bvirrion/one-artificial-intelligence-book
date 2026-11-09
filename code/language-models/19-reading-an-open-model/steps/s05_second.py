import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from release import PUBLISHED, TINYLLAMA, count, numel, on_meta, read  # noqa: E402

c = TINYLLAMA
V, d, N = c["vocab_size"], c["hidden_size"], c["num_hidden_layers"]
h, g, ff = c["num_attention_heads"], c["num_key_value_heads"], c["intermediate_size"]
d_h = d // h
parts = {
    "token table": V * d,
    "positions: rotary, no table": 0,
    "queries and outputs, no biases": N * 2 * d * d,
    f"keys and values: {g} of {h} heads": N * 2 * d * g * d_h,
    "SwiGLU: gate, up, down": N * 3 * d * ff,
    "RMSNorm, a gain only": (2 * N + 1) * d,
    "head, untied": V * d if not c["tie_word_embeddings"] else 0,
}
for part, n in parts.items():
    print(f"{part:34s} {n:15,}")
total = sum(parts.values())
hub = PUBLISHED["tinyllama"]["hub_file"]
print(f"{'total':34s} {total:15,}   Hub file {hub:,}: difference {total - hub}")
a = read(c)
print(f"formula in release.py {count(a)['total']:,}; built on meta {numel(on_meta(a)):,}")
