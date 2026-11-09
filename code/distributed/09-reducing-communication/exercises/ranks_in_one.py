"""The chapter's synchronous methods with four ranks simulated in one process, for the exercises and the problem.

Every rank of a synchronous method holds the same weights, so one model can compute the four ranks' gradients in turn
(each on its 8 windows of the global 32, drawn as s01 draws them) and apply the method's arithmetic to them. Only the
sockets are missing; the windows, the residuals and the optimiser are the four ranks' own.
"""
import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.model import TinyGPT
from lab.trainer import evaluate, split

WORLD, PER_RANK, BLOCK, WIDTH, FRACTION = 4, 8, 32, 32, 0.01
tok, tokens = load_sample()
train_data, val_data = split(tokens)


def top_k(grad, residual, feedback):
    total = residual + grad if feedback else grad
    idx = total.abs().topk(max(1, int(FRACTION * grad.numel()))).indices
    sent = torch.zeros_like(total).index_copy_(0, idx, total[idx])
    return sent, (total - sent if feedback else residual)


def int8(grad, residual, feedback):
    total = residual + grad
    scale = total.abs().max() / 127
    sent = torch.round(total / scale).to(torch.int8) * scale
    return sent, total - sent


def sign(grad, residual, feedback):
    total = residual + grad if feedback else grad
    sent = total.abs().mean() * torch.where(total >= 0, 1.0, -1.0)
    return sent, (total - sent if feedback else residual)


METHODS = {"all-reduce": None, "top 1 %": (top_k, False), "top 1 % + feedback": (top_k, True),
           "8 bits + feedback": (int8, True), "sign": (sign, False), "sign + feedback": (sign, True)}


def run(method, rate=1.0, steps=300, seed=0, target=None, trace=None):
    """Validation loss after `steps`; with `target`, the first step (evaluated every 10) at or below it, or None."""
    torch.manual_seed(seed)
    model = TinyGPT(tok.vocab_size, d=WIDTH, block_size=BLOCK)
    params = list(model.parameters())
    opt = torch.optim.SGD(params, lr=rate, momentum=0.9)
    g = torch.Generator().manual_seed(100 + seed)
    residuals = [torch.zeros(sum(p.numel() for p in params)) for _ in range(WORLD)]
    for step in range(1, steps + 1):
        x, y = global_batch(train_data, g, 1, WORLD * PER_RANK, BLOCK, 0)  # the same 32 windows as the four ranks
        sent = []
        for r in range(WORLD):
            xs, ys = x[r * PER_RANK : (r + 1) * PER_RANK], y[r * PER_RANK : (r + 1) * PER_RANK]
            loss = F.cross_entropy(model(xs).flatten(0, 1), ys.flatten())
            grad = torch.cat([t.reshape(-1) for t in torch.autograd.grad(loss, params)])
            if METHODS[method] is None:
                sent.append(grad)
            else:
                compress, feedback = METHODS[method]
                out, residuals[r] = compress(grad, residuals[r], feedback)
                sent.append(out)
        mean = sum(sent) / WORLD
        if trace is not None:
            trace.append((step, mean, residuals[0].norm().item()))  # the mean sent; rank 0's residual size
        if not mean.isfinite().all():
            return float("nan") if target is None else None
        for p, part in zip(params, torch.split(mean, [p.numel() for p in params]), strict=True):
            p.grad = part.view_as(p).clone()
        opt.step()
        if target is not None and step % 10 == 0 and evaluate(model, val_data, BLOCK)[0] <= target:
            return step
    return evaluate(model, val_data, BLOCK)[0] if target is None else None


if __name__ == "__main__":
    print(f"all-reduce, simulated: validation loss {run('all-reduce'):.3f}")
