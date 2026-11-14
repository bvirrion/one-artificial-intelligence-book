"""Exercise 8: a tuned lens, one affine map per block trained to match the model's own output, against the
logit lens, on held-out windows."""
import torch
from lab.base_model import base_model
from lab.corpus import batch, load_corpus
from lab.interp import logit_lens, run_with_cache
from torch.nn.functional import cross_entropy, kl_div, log_softmax

torch.manual_seed(0)
model, tok = base_model("base")
corpus = load_corpus("base")
names = ["resid.0", "resid.1", "resid.2"]
x, _ = batch(corpus.train, 64, 64, torch.Generator().manual_seed(5))
logits, cache = run_with_cache(model, x, names)
target = log_softmax(logits, -1)
vx, vy = batch(corpus.val, 128, 128, torch.Generator().manual_seed(11))
vlogits, vcache = run_with_cache(model, vx, names)
print("block    logit lens   tuned lens   (val loss; the model's own is "
      f"{cross_entropy(vlogits.flatten(0, 1), vy.flatten()):.3f})")
for name in names:
    lens = torch.nn.Linear(128, 128)
    torch.nn.init.zeros_(lens.weight)
    torch.nn.init.zeros_(lens.bias)  # starts as the logit lens: x + 0
    opt = torch.optim.Adam(lens.parameters(), lr=3e-3)
    for _ in range(150):
        opt.zero_grad()
        # lab.interp.logit_lens runs without gradient, so the norm and head are called here
        out = log_softmax(model.head(model.norm(cache[name] + lens(cache[name]))), -1)
        kl_div(out, target, log_target=True, reduction="batchmean").backward()
        opt.step()
    with torch.no_grad():
        tuned = model.head(model.norm(vcache[name] + lens(vcache[name])))
    plain = logit_lens(model, vcache[name])
    print(f"{name:<8} {cross_entropy(plain.flatten(0, 1), vy.flatten()):10.3f}   "
          f"{cross_entropy(tuned.flatten(0, 1), vy.flatten()):10.3f}")
