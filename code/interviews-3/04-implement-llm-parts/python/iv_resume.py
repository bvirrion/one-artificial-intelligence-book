import io

import torch
import torch.nn.functional as F


def train_steps(model, opt, gen, data, steps, T=16, B=4):
    """Train on random windows of data, drawn with the generator gen."""
    for _ in range(steps):
        s = torch.randint(0, len(data) - T, (B,), generator=gen)
        x = torch.stack([data[i : i + T] for i in s])
        y = torch.stack([data[i + 1 : i + T + 1] for i in s])
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def save(model, opt, gen, step):
    """Everything the next step depends on: weights, optimiser state, random state."""
    buf = io.BytesIO()
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                "rng": gen.get_state(), "step": step}, buf)
    return buf.getvalue()


def load(blob, model, opt, gen):
    state = torch.load(io.BytesIO(blob))
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    gen.set_state(state["rng"])
    return state["step"]
