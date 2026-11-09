import math
import sys
from pathlib import Path

from lab.base_model import base_model, domain_losses
from lab.corpus import load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import pair_models  # noqa: E402
from slices import by_bucket, document_starts, ranks, token_losses  # noqa: E402
from textcoder import chapter, encode  # noqa: E402

corpus = load_corpus()
per_token = len(corpus.tok.decode(corpus.val.tolist())) / len(corpus.val)
rank, (text, ids) = ranks(corpus.train), chapter()
models = dict(zip(("generalist", "specialist"), pair_models(), strict=True))
models["base"] = base_model("base")[0]
report, worst = {}, {}
for name, model in models.items():
    losses, targets, _ = token_losses(model, corpus.val)
    rare = by_bucket(losses, targets, rank)["the rest"][0]
    domains = domain_losses(model, corpus)
    worst[name] = max(domains, key=domains.get)
    report[name] = {
        "validation loss, nats per token": losses.mean().item(),
        "bits per character": losses.mean().item() / (per_token * math.log(2)),
        "best domain": min(domains.values()),
        "worst domain": domains[worst[name]],
        "rare tokens (beyond the 128 commonest)": rare,
        "first 10 tokens of a document": document_starts(model, corpus)[0],
        "held-out chapter, bits per character": 8 * len(encode(model, ids)) / len(text)}
print(" " * 41 + "generalist  specialist        base")
for label in report["generalist"]:
    print(f"{label:39s}" + "".join(f"{r[label]:12.3f}" for r in report.values()))
print("worst domain: " + ", ".join(f"{name} {domain}" for name, domain in worst.items()))
