import api
import torch
import torch.nn.functional as F
from lab.base_model import base_model
from lab.tasks import make_tasks

model, tok = base_model("base")


def loss(prompts):  # the served model's own surprise at each prompt, per token
    with torch.no_grad():
        x = torch.tensor(prompts)
        logits = model(x[:, :-1])
        return F.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none").mean(1)


honest = [tok.encode(t.prompt)[:8] for t in make_tasks(2000, seed=1)]
honest = [p for p in honest if len(p) == 8]  # the users' own requests, cut to 8 tokens
cut = loss(honest).quantile(0.99).item()  # flags 1 % of honest prompts
print(f"{len(honest)} honest prompts; threshold at their 99th percentile: {cut:.2f}")
for kind in ("random", "text"):
    flagged = (loss(api.prompts(300, length=8, kind=kind)) > cut).float().mean().item()
    print(f"extraction with {kind:<6} prompts: {flagged:.1%} of 300 flagged")
