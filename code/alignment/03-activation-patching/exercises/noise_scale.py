"""Exercise 5: causal tracing's noise at 1, 3 and 10 times the embeddings' standard deviation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
from lab.assistant import assistant  # noqa: E402
from lab.interp import run_with_cache, run_with_patch  # noqa: E402
from pairs import batch, word_pairs  # noqa: E402

model, tok = assistant("base")
clean, corrupt, right, wrong = batch(tok, word_pairs(model, tok, n=200))
_, cache = run_with_cache(model, clean, ["resid.0"])
spread = model.token.weight.std().item()


def logp(logits):
    return logits[:, -1].log_softmax(-1).gather(1, right[:, None])[:, 0].mean().item()


high = logp(model(clean))
print("noise (sd)   log p noised   embed word 1 clean   resid.0 word 1   resid.0 assistant")
for scale in (1, 3, 10):
    noise = scale * spread * torch.randn(len(clean), 3, model.cfg.d,
                                         generator=torch.Generator().manual_seed(0))

    def noisy(skip=None, noise=noise):
        extra = noise.clone()
        extra[:, [skip - 9] if skip else []] = 0
        return lambda t: torch.cat([t[:, :9], t[:, 9:12] + extra, t[:, 12:]], 1)

    low = logp(run_with_patch(model, clean, {"embed": noisy()}))
    shares = [logp(run_with_patch(model, clean, {"embed": noisy(9)}))]
    for p in (9, 13):
        shares.append(logp(run_with_patch(model, clean, {"embed": noisy(),
                                                          "resid.0": ([p], cache["resid.0"][:, [p]])})))
    s = [(v - low) / (high - low) for v in shares]
    print(f"{scale:10d}   {low:12.2f}   {s[0]:18.2f}   {s[1]:14.2f}   {s[2]:17.2f}")
