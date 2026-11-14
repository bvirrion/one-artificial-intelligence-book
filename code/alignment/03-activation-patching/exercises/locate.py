"""Weekend problem: the smallest set of component outputs whose clean values restore 0.8 of the
clean run, found greedily, under two metrics and two corruptions."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
from lab.assistant import assistant  # noqa: E402
from lab.interp import run_with_cache, run_with_patch  # noqa: E402
from pairs import batch, bootstrap, word_pairs  # noqa: E402

model, tok = assistant("base")
clean, corrupt, right, wrong = batch(tok, word_pairs(model, tok, n=200))
candidates = [(f"{k}.{b}", p) for b in range(4) for k in ("attn", "mlp") for p in (9, 13)]
candidates += [(f"head.{b}.{j}", 13) for b in range(4) for j in range(4)]
_, cache = run_with_cache(model, clean, sorted({s for s, _ in candidates}))
spread = model.token.weight.std().item()
noise = 3 * spread * torch.randn(len(clean), 3, model.cfg.d, generator=torch.Generator().manual_seed(0))


def noisy(t):
    return torch.cat([t[:, :9], t[:, 9:12] + noise, t[:, 12:]], 1)


def logit_diff(lg):  # against the corrupted word's letter
    return lg[:, -1].gather(1, right[:, None])[:, 0] - lg[:, -1].gather(1, wrong[:, None])[:, 0]


def logp(lg):
    return lg[:, -1].log_softmax(-1).gather(1, right[:, None])[:, 0]


def prob(lg):
    return lg[:, -1].softmax(-1).gather(1, right[:, None])[:, 0]


SETTINGS = [("replaced word", "logit diff", logit_diff), ("replaced word", "probability", prob),
            ("noised word", "log p", logp), ("noised word", "probability", prob)]
CORRUPTIONS = {"replaced word": (corrupt, {}), "noised word": (clean, {"embed": noisy})}
TARGET = float(sys.argv[1]) if len(sys.argv) > 1 else 0.8


def run(chosen, target, base):
    patch = dict(base)
    for site in {s for s, _ in chosen}:
        positions = [p for s, p in chosen if s == site]
        patch[site] = (positions, cache[site][:, positions])
    with torch.no_grad():
        return run_with_patch(model, target, patch)


for cname, mname, metric in SETTINGS:
    target, base = CORRUPTIONS[cname]
    with torch.no_grad():
        high, low = metric(model(clean)).mean(), metric(run_with_patch(model, target, base)).mean()

    def share(lg, metric=metric, high=high, low=low):
        return (metric(lg) - low) / (high - low)

    chosen, best = [], 0.0
    while best < TARGET and len(chosen) < 8:
        scores = {c: share(run(chosen + [c], target, base)).mean().item()
                  for c in candidates if c not in chosen}
        pick = max(scores, key=scores.get)
        chosen.append(pick)
        best = scores[pick]
    lo, hi = bootstrap(share(run(chosen, target, base)))
    sites = ", ".join(f"{s}@{p}" for s, p in chosen)
    print(f"{cname:<13} {mname:<11} {len(chosen)} sites, {best:.2f} [{lo:.2f}, {hi:.2f}]: {sites}")
