"""Exercise 6: what decay does to the rows of the token table. G3 trained with the lab's rule, which decays the
table, and by type, which does not: the mean norm of the rows of the 50 commonest and the 50 rarest tokens."""
import torch
from _step import run

ns = run("s10_compare.py", stop="RULES = {")
counts = torch.bincount(ns["corpus"].train, minlength=ns["G3"].vocab_size)
order = counts.argsort()
rare, common = order[:50], order[-50:]
print(f"rarest 50 tokens: {counts[rare].sum().item():,} occurrences; commonest 50: {counts[common].sum().item():,}")
print(f"{'rule':<20}{'commonest rows':>16}{'rarest rows':>13}{'held-out':>10}")
for name, rule in (("the lab's, matrices", ns["LAB_RULE"]), ("by type", ns["by_type"])):
    model, loss = ns["train"](rule)
    norms = model.token.weight.detach().norm(dim=1)
    print(f"{name:<20}{norms[common].mean():16.3f}{norms[rare].mean():13.3f}{loss:10.3f}")
torch.manual_seed(1)
print(f"untrained: every row about {ns['GPT'](ns['G3']).token.weight.detach().norm(dim=1).mean():.3f}")
