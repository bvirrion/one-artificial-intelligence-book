import sys
from pathlib import Path

from lab.base_model import base_model
from lab.corpus import load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import pair_models  # noqa: E402
from slices import BUCKETS, by_bucket, ranks, token_losses  # noqa: E402

corpus = load_corpus()
rank = ranks(corpus.train)
models = dict(zip(("generalist", "specialist"), pair_models(), strict=True))
models["base"] = base_model("base")[0]
scored = {name: token_losses(model, corpus.val) for name, model in models.items()}


def row(label, values):
    print(f"{label:24s}" + "".join(f"{v:12.3f}" for v in values))


print(" " * 24 + "  generalist  specialist        base")
row("all tokens", [losses.mean() for losses, _, _ in scored.values()])
print("target's frequency in training (share of tokens)")
for bucket in BUCKETS:
    cut = [by_bucket(losses, targets, rank)[bucket] for losses, targets, _ in
           scored.values()]
    row(f"  {bucket} ({cut[0][1]:.2f})", [loss for loss, _ in cut])
print("position in the window")
for label, (lo, hi) in {"0": (0, 1), "1 to 9": (1, 10), "10 and later": (10, 128)}.items():
    row(f"  {label}", [losses[(at >= lo) & (at < hi)].mean()
                       for losses, _, at in scored.values()])
