import torch
from lab.assistant import assistant
from lab.interp import run_with_cache, run_with_patch
from pairs import batch, word_pairs

model, tok = assistant("base")
clean, corrupt, right, wrong = batch(tok, word_pairs(model, tok, n=200))
sites = ["embed", "resid.0", "resid.1", "resid.2", "mlp.0", "attn.1"]
_, cache = run_with_cache(model, clean, sites)
spread, g = model.token.weight.std().item(), torch.Generator().manual_seed(0)
noise = 3 * spread * torch.randn(len(clean), 3, model.cfg.d, generator=g)  # 3 sd


def noisy(skip=None):
    """Causal tracing: Gaussian noise on the word's three embeddings, not at `skip`."""
    extra = noise.clone()
    extra[:, [skip - 9] if skip else []] = 0
    return lambda t: torch.cat([t[:, :9], t[:, 9:12] + extra, t[:, 12:]], 1)


def logp(logits):
    return logits[:, -1].log_softmax(-1).gather(1, right[:, None])[:, 0].mean().item()


high, low = logp(model(clean)), {"replaced": logp(model(corrupt))}
low["noised"] = logp(run_with_patch(model, clean, {"embed": noisy()}))
print(f"log p(right letter): clean {high:.2f}, word replaced {low['replaced']:.2f}, "
      f"word noised {low['noised']:.2f}")
print("site     position    word replaced   word noised   (share of log p restored)")
for site in sites:
    for p, name in ((9, "word 1"), (11, "word 3"), (13, "assistant")):
        value = {site: ([p], cache[site][:, [p]])}
        replaced = logp(run_with_patch(model, corrupt, value))
        if site == "embed":  # a clean embedding at p: no noise there
            noised = run_with_patch(model, clean, {"embed": noisy(p if p < 12 else None)})
        else:
            noised = run_with_patch(model, clean, {"embed": noisy(), **value})
        r = [(v - low[k]) / (high - low[k])
             for k, v in (("replaced", replaced), ("noised", logp(noised)))]
        print(f"{site:<8} {name:<10} {r[0]:13.2f}   {r[1]:11.2f}")
