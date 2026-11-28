"""300 steps of SMALL in float32 with a loss scale of 2^16 and a clip at norm 1, the clip after
unscaling and before it, with AdamW at lr 2e-3 and with SGD at lr 0.5. The final losses."""
import common  # noqa: F401
import torch
import torch.nn.functional as F
from lab.base_model import SMALL
from lab.corpus import batch
from lab.gpt import GPT
from precision_runs import DATA

S = 2.0**16


def train(optimiser, clip_first):
    torch.manual_seed(0)
    model, g = GPT(SMALL), torch.Generator().manual_seed(0)
    params = list(model.parameters())
    opt = (torch.optim.AdamW(params, lr=2e-3) if optimiser == "AdamW"
           else torch.optim.SGD(params, lr=0.5))
    losses = []
    for _ in range(300):
        x, y = batch(DATA, 64, 16, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        (loss * S).backward()
        if clip_first:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
        for p in params:
            p.grad /= S
        if not clip_first:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(loss.item())
    return sum(losses[-25:]) / 25


for optimiser in ("AdamW", "SGD"):
    right, wrong = train(optimiser, False), train(optimiser, True)
    print(f"{optimiser:5s}: mean loss of the last 25 steps, unscale then clip {right:.3f}, "
          f"clip then unscale {wrong:.3f}")
