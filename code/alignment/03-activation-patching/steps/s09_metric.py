import torch
from lab.assistant import assistant
from lab.interp import run_with_cache, run_with_patch
from pairs import batch, logit_diff, word_pairs

model, tok = assistant("base")
clean, corrupt, right, wrong = batch(tok, word_pairs(model, tok, n=200))
sites = ["resid.0", "resid.1", "resid.2"]
_, cache = run_with_cache(model, clean, sites)


def scores(logits):
    """Three metrics of a run: logit difference, probability of the right letter, accuracy."""
    p = logits[:, -1].softmax(-1).gather(1, right[:, None])[:, 0]
    top = logits[:, -1].argmax(-1)
    return torch.stack([logit_diff(logits, right, wrong), p, (top == right).float()]).mean(1)


with torch.no_grad():
    high, low = scores(model(clean)), scores(model(corrupt))
print("clean  :", "  ".join(f"{v:6.3f}" for v in high.tolist()), "  (logit diff, p, acc.)")
print("corrupt:", "  ".join(f"{v:6.3f}" for v in low.tolist()))
print("site     position    logit diff   probability   accuracy   (share restored)")
for site in sites:
    for p, name in ((9, "word 1"), (13, "assistant")):
        with torch.no_grad():
            logits = run_with_patch(model, corrupt, {site: ([p], cache[site][:, [p]])})
        patched = scores(logits)
        share = (patched - low) / (high - low)
        print(f"{site:<8} {name:<10} {share[0]:10.2f}   {share[1]:11.2f}   {share[2]:8.2f}")
