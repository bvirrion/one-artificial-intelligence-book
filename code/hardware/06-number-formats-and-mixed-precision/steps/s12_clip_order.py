"""Clip the gradient to norm 1 under a loss scale of 2^16, after unscaling it and before: the
norm the clip measures, and the norm of the gradient the optimiser then sees, on one step."""
import copy

import torch
import torch.nn.functional as F
from precision_runs import warm

model, _, (x, y) = warm(50)
for order in ("unscale, then clip", "clip, then unscale"):
    m = copy.deepcopy(model)
    params = list(m.parameters())
    opt = torch.optim.AdamW(params, lr=2e-3)
    scaler = torch.amp.GradScaler("cpu", init_scale=2.0**16)
    scaler.scale(F.cross_entropy(m(x).flatten(0, 1), y.flatten())).backward()
    if order == "unscale, then clip":
        scaler.unscale_(opt)  # divides every gradient by the scale, in place
        measured = torch.nn.utils.clip_grad_norm_(params, 1.0)  # returns the norm before
    else:
        measured = torch.nn.utils.clip_grad_norm_(params, 1.0)  # the scaled gradient's norm
        scaler.unscale_(opt)
    seen = torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in params]))
    print(f"{order}: the clip measures {measured:9.4g}, the optimiser sees {seen:.4g}")
