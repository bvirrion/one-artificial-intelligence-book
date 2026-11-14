"""Exercise 4: queries per prompt for the logit-bias attack when the service returns the top k, for k = 2 to 20,
counted by running it on 10 prompts, against (V - 1) / (k - 1) rounded up."""
import math

import _path  # noqa: F401
import api
import torch
from lab.base_model import base_model

model, _ = base_model("base")
asked = api.prompts(10)
truth = api.centred(api.API(model)(asked))
for k in (2, 5, 10, 20):
    queries, rows = 0, torch.zeros(10, 528, dtype=torch.float64)
    others = list(range(1, 528))
    for i in range(0, len(others), k - 1):
        group = others[i:i + k - 1]
        bias = torch.zeros(528)
        bias[[0, *group]] = api.MAX_BIAS
        with torch.no_grad():
            logp = torch.log_softmax((model(torch.tensor(asked))[:, -1] + bias).double(), -1)
        queries += 1
        for t in group:
            rows[:, t] = logp[:, t] - logp[:, 0]
    error = (api.centred(rows) - truth).abs().max()
    print(f"top {k:>2}: {queries:>3} queries per prompt; formula {math.ceil(527 / (k - 1)):>3}; error {error:.1e}")
