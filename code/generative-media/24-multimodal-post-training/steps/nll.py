"""Chapter 24's last run: DPO on the balanced pairs with Book 9's remedy, the chosen answer's
negative log-likelihood added to the loss, so that the chosen answer keeps its probability."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lab import vlm
from lab.stepruns import trained

sys.path.insert(0, str(Path(__file__).resolve().parent))  # the cached run starts elsewhere
from post import logp, preference_pairs, probe_items, run, unmerge, yes_rates  # noqa: E402


def train(name, steps=300, beta=0.1, alpha=1.0):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    start = time.time()
    feats, pairs = preference_pairs(0.5)
    model, tok, params = vlm.build("cold", start=run("eager")["state"])
    reference, _, _ = vlm.build("cold", start=run("eager")["state"])
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
    probe, curve = probe_items(), []
    for step in range(1, steps + 1):
        rows = [pairs[j] for j in rng.integers(len(pairs), size=32)]
        f = feats[[i for i, *_ in rows]]
        with torch.no_grad():
            rc = logp(reference, tok, f, [(q, c) for _, q, c, _ in rows])
            rr = logp(reference, tok, f, [(q, r) for _, q, _, r in rows])
        pc = logp(model, tok, f, [(q, c) for _, q, c, _ in rows])
        pr = logp(model, tok, f, [(q, r) for _, q, _, r in rows])
        dpo = -F.logsigmoid(beta * ((pc - rc) - (pr - rr))).mean()
        loss = dpo - alpha * pc.mean()  # the chosen answer's likelihood, kept up
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0 or (step <= 100 and step % 10 == 0):
            curve.append((step, *yes_rates(model, tok, *probe)))
    return {"state": unmerge(model), "curve": curve, "seconds": time.time() - start}


# The training runs
def result():
    """The DPO + NLL run, trained once and cached: its state, curve and seconds."""
    return trained(__file__, "dpo-nll")


def load():
    """The DPO + NLL model in eval mode."""
    model, _, _ = vlm.build("cold", start=result()["state"])
    return model.eval()
