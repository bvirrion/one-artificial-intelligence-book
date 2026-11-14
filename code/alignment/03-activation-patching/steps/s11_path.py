import torch
from lab.assistant import assistant
from lab.interp import head_output, run_with_cache, run_with_patch
from pairs import batch, logit_diff, word_pairs

model, tok = assistant("base")
clean, corrupt, right, wrong = batch(tok, word_pairs(model, tok, n=200))
heads = [f"head.{block}.{j}" for block in range(4) for j in range(4)]
_, c = run_with_cache(model, clean, heads)
_, k = run_with_cache(model, corrupt, heads)
with torch.no_grad():
    high = logit_diff(model(clean), right, wrong)
    low = logit_diff(model(corrupt), right, wrong)


def share(logits):
    return ((logit_diff(logits, right, wrong) - low) / (high - low)).mean().item()


def add_at_last(delta):
    def fn(t):
        t = t.clone()
        t[:, 13] += delta
        return t

    return fn


print("head      total effect   direct path to the output")
for site in heads:
    block, j = int(site.split(".")[1]), int(site.split(".")[2])
    with torch.no_grad():
        total = share(run_with_patch(model, corrupt, {site: ([13], c[site][:, [13]])}))
        # path patching: the head's change reaches the final stream only; blocks read the old
        delta = head_output(model, block, j, c[site] - k[site])[:, 13]
        direct = share(run_with_patch(model, corrupt, {"resid.3": add_at_last(delta)}))
    print(f"{site:<9} {total:12.2f}   {direct:25.2f}")
