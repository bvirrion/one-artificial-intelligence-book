import torch
from lab.base_model import base_model
from lab.chat import SPECIALS
from lab.corpus import batch, load_corpus
from lab.distill import soft_kl

teacher, _ = base_model("base")
student, _ = base_model("small")
x, _ = batch(load_corpus().val, 64, 16, torch.Generator().manual_seed(1))
with torch.no_grad():
    t, s = teacher(x), student(x)
# the special ids never occur in text: rule them out
t[..., min(SPECIALS.values()):] = float("-inf")
p, q = t.softmax(-1), s.softmax(-1)
print("written out, p * (log p - log q):", (p * (p.log() - q.log())).sum(-1).mean().item())
print("written out, with a floor on p:   ",
      (p * (p.clamp_min(1e-12).log() - q.log())).sum(-1).mean().item())
print("lab.distill.soft_kl:              ", soft_kl(s, t).mean().item())
