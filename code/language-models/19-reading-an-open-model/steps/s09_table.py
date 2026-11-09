import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from release import CONFIGS, active, count, read  # noqa: E402

models = {name: read(config) for name, config in CONFIGS.items()}
rows = {
    "layers x width": lambda a: f"{a.layers} x {a.d}",
    "vocabulary, context": lambda a: f"{a.vocab}, {a.context}",
    "norm": lambda a: "LayerNorm" if a.norm == "layer" else "RMSNorm",
    "position": lambda a: a.position,
    "feed-forward": lambda a: ("GELU" if a.activation == "gelu" else "SwiGLU") + f" {a.ff}",
    "query / key-value heads": lambda a: f"{a.heads} / {a.kv_heads}",
    "experts, top-k": lambda a: f"{a.experts}, top-{a.top_k}" if a.experts else "none",
    "QK-norm": lambda a: "yes" if a.qk_norm else "no",
    "biases": lambda a: "yes" if a.bias else "no",
    "head tied to tokens": lambda a: "yes" if a.tied else "no",
    "parameters": lambda a: f"{count(a)['total'] / 1e6:,.1f}M",
    "active per token": lambda a: f"{active(a) / 1e6:,.1f}M",
}
print(f"{'':24s}" + "".join(f"{name:>16s}" for name in models))
for label, cell in rows.items():
    print(f"{label:24s}" + "".join(f"{cell(a):>16s}" for a in models.values()))
print("share of parameters, %")
for part in ("token", "head", "position", "attention", "feed_forward", "router"):
    shares = [100 * count(a)[part] / count(a)["total"] for a in models.values()]
    print(f"  {part:22s}" + "".join(f"{s:16.2f}" for s in shares))
