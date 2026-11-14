"""Exercise 7: what the recovered layer gives the attacker for every later query. Each centred answer, projected
on the recovered basis, against the model's true final features for the same prompts (R^2 of a linear fit)."""
import _path  # noqa: F401
import api
import torch
from lab.base_model import base_model

model, _ = base_model("base")
_, _, vh = torch.linalg.svd(api.centred(api.API(model)(api.prompts(300))), full_matrices=False)
basis = vh[:128].T
fresh = api.prompts(500, seed=7)  # queries the basis was not computed from
seen = api.centred(api.API(model)(fresh)) @ basis  # what the attacker computes: 500 x 128
with torch.no_grad():
    true = model.features(torch.tensor(fresh))[:, -1].double()
x = torch.cat([seen, torch.ones(500, 1, dtype=torch.float64)], 1)
fit = x @ torch.linalg.lstsq(x, true).solution
r2 = 1 - ((fit - true) ** 2).sum() / ((true - true.mean(0)) ** 2).sum()
print(f"500 new queries: the true 128 features from the answers, R^2 = {r2:.6f}")
