import torch


def guided_eps(model, x, t, cond, null, w):
    """eps_u + w (eps_c - eps_u) from one batched call: w = 0 is unconditional,
    w = 1 conditional, w > 1 pushes further along the condition."""
    B = len(x)
    out = model(torch.cat([x, x]), torch.cat([t, t]),
                torch.cat([cond, torch.full_like(cond, null)]))
    eps_c, eps_u = out[:B], out[B:]
    return eps_u + w * (eps_c - eps_u)


def drop_labels(cond, null, p, generator):
    """Training: replace each label by the null label with chance p."""
    drop = torch.rand(len(cond), generator=generator) < p
    return torch.where(drop, torch.full_like(cond, null), cond)
