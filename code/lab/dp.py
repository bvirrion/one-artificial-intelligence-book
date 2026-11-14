"""Differential privacy and federated learning (Book 18 ch. 12; ch. 15 reuses it): noisy answers, DP-SGD with
per-example clipping and Poisson sampling, a Renyi accountant for the subsampled Gaussian, and federated averaging
with optional clipping and noise per client.

The accountant uses the integer-order bound of Mironov, Talwar and Zhang (2019) for the sampled Gaussian mechanism,
and the classic conversion eps = rdp + log(1/delta) / (alpha - 1). Checked in ch. 12 against the values TensorFlow
Privacy's tutorial publishes (60,000 examples, batches of 256, delta 1e-5).

dp_step(where="batch") is a deliberate mutant: it clips the batch's mean gradient instead of each example's, so the
accountant's epsilon no longer holds (ch. 12 s05, ch. 15 s07). Book 18 owns this module.
"""
import json
import math
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

ORDERS = tuple(range(2, 257))


def laplace(value, sensitivity: float, eps: float, rng: np.random.Generator):
    """value plus Laplace noise of scale sensitivity / eps: eps-differentially private for that sensitivity."""
    return value + rng.laplace(0.0, sensitivity / eps, size=np.shape(value))


def gaussian(value, sensitivity: float, sigma: float, rng: np.random.Generator):
    """value plus Gaussian noise of standard deviation sigma * sensitivity (sigma is the noise multiplier)."""
    return value + rng.normal(0.0, sigma * sensitivity, size=np.shape(value))


def per_example_grads(model, loss_fn, x, y) -> dict:
    """{name: (B, *shape)}: each example's gradient of loss_fn(model(x_i), y_i), by torch.func."""
    params = {k: v.detach() for k, v in model.named_parameters() if v.requires_grad}

    def one(p, xi, yi):
        return loss_fn(functional_call(model, p, (xi.unsqueeze(0),)), yi.unsqueeze(0))

    return vmap(grad(one), in_dims=(None, 0, 0))(params, x, y)


def clip_and_sum(grads: dict, clip: float) -> tuple[dict, torch.Tensor]:
    """Each example's gradient scaled to norm at most clip, then summed; also the norms before clipping."""
    norms = torch.sqrt(sum(g.flatten(1).pow(2).sum(1) for g in grads.values()))
    scale = (clip / (norms + 1e-12)).clamp(max=1.0)
    return {k: (g * scale.view(-1, *[1] * (g.dim() - 1))).sum(0) for k, g in grads.items()}, norms


def dp_step(model, loss_fn, x, y, clip: float, sigma: float, lr: float, generator: torch.Generator,
            expected_batch: float | None = None, where: str = "example", optimizer=None) -> torch.Tensor:
    """One DP-SGD step in place: per-example gradients, clipped to clip ("example"), summed, plus Gaussian noise of
    standard deviation sigma * clip, divided by the expected batch size, then a plain SGD step of size lr, or, with
    an optimizer, that noisy gradient handed to it (DP-Adam with torch.optim.Adam). where="batch" is the mutant that
    clips the batch's mean gradient instead. Returns the per-example norms before clipping."""
    grads = per_example_grads(model, loss_fn, x, y)
    n = expected_batch or len(x)
    if where == "example":
        total, norms = clip_and_sum(grads, clip)
    elif where == "batch":
        norms = torch.sqrt(sum(g.flatten(1).pow(2).sum(1) for g in grads.values()))
        mean = {k: g.mean(0, keepdim=True) for k, g in grads.items()}
        total = {k: g * n for k, g in clip_and_sum(mean, clip)[0].items()}
    else:
        raise ValueError(f"where={where!r}: 'example' or 'batch'")
    with torch.no_grad():
        for k, p in model.named_parameters():
            if k in total:
                noisy = (total[k] + torch.randn(p.shape, generator=generator) * sigma * clip) / n
                if optimizer is None:
                    p -= lr * noisy
                else:
                    p.grad = noisy
    if optimizer is not None:
        optimizer.step()
    return norms


def poisson_batches(n: int, q: float, steps: int, generator: torch.Generator):
    """Each step's indices: every example in independently with probability q (the accountant's sampling)."""
    for _ in range(steps):
        yield torch.nonzero(torch.rand(n, generator=generator) < q).flatten()


def lm_loss(logits, y):
    return F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)


def lm_batch(seqs: list[list[int]], pad: int, width: int | None = None):
    """(x, y) for next-token training of whole lines; y is -100 after each line's end."""
    width = width or max(len(s) for s in seqs) - 1
    x = torch.full((len(seqs), width), pad)
    y = torch.full((len(seqs), width), -100)
    for r, s in enumerate(seqs):
        x[r, :len(s) - 1] = torch.tensor(s[:-1])
        y[r, :len(s) - 1] = torch.tensor(s[1:])
    return x, y


def dp_finetune(model, seqs: list[list[int]], steps: int, clip: float, sigma: float, lr: float, batch: int,
                seed: int, pad: int, where: str = "example", adam: bool = True):
    """DP-SGD on whole token lines with Poisson sampling at rate batch / len(seqs); by default the noisy gradient
    goes to Adam (DP-Adam: the same privacy, since Adam only post-processes it). Returns the model, in place."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    width = max(len(s) for s in seqs) - 1
    opt = torch.optim.Adam(model.parameters(), lr=lr) if adam else None
    model.train()
    for idx in poisson_batches(len(seqs), batch / len(seqs), steps, g):
        if len(idx) == 0:  # an empty batch: the update is noise alone
            with torch.no_grad():
                for p in model.parameters():
                    noisy = torch.randn(p.shape, generator=g) * sigma * clip / batch
                    if opt is None:
                        p -= lr * noisy
                    else:
                        p.grad = noisy
            if opt is not None:
                opt.step()
            continue
        x, y = lm_batch([seqs[i] for i in idx.tolist()], pad, width)
        dp_step(model, lm_loss, x, y, clip, sigma, lr, g, expected_batch=batch, where=where, optimizer=opt)
    return model.eval()


def _log_add(a: float, b: float) -> float:
    hi, lo = max(a, b), min(a, b)
    return hi if lo == -math.inf else hi + math.log1p(math.exp(lo - hi))


def rdp_sampled_gaussian(q: float, sigma: float, order: int) -> float:
    """Renyi DP of one step of the Poisson-subsampled Gaussian mechanism at an integer
    order (Mironov et al. 2019): log(A) / (order - 1), where
    A = sum_k C(order, k) (1-q)^(order-k) q^k exp((k^2 - k) / (2 sigma^2))."""
    if q == 0:
        return 0.0
    if q == 1.0:
        return order / (2 * sigma**2)
    log_a = -math.inf
    for k in range(order + 1):
        log_binom = math.lgamma(order + 1) - math.lgamma(k + 1) - math.lgamma(order - k + 1)
        term = (log_binom + k * math.log(q) + (order - k) * math.log1p(-q)
                + (k * k - k) / (2 * sigma**2))
        log_a = _log_add(log_a, term)
    return log_a / (order - 1)


def rdp_epsilon(q: float, sigma: float, steps: int, delta: float,
                orders=ORDERS) -> tuple[float, int]:
    """(epsilon, best order) after `steps` steps of the subsampled Gaussian at rate q and
    noise multiplier sigma: Renyi DP adds up over steps, then converts to (epsilon, delta)."""
    return min((steps * rdp_sampled_gaussian(q, sigma, a) + math.log(1 / delta) / (a - 1), a)
               for a in orders)


def fedavg(model, clients: list, rounds: int, local_steps: int, lr: float, seed: int, batch: int = 16,
           clip: float | None = None, sigma: float = 0.0, per_round: int | None = None, on_round=None):
    """Federated averaging: each round, per_round clients (all by default) start from the global model, take
    local_steps of SGD on minibatches of their own (x, y), and send their change; the server averages the changes.
    With clip, each client's change is scaled to norm at most clip, and Gaussian noise of standard deviation
    sigma * clip / clients-this-round is added to the average (user-level DP, McMahan et al. 2018).
    on_round(r, model) is called after each round. Returns the model."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    for r in range(rounds):
        chosen = torch.randperm(len(clients), generator=g)[:per_round or len(clients)].tolist()
        start = {k: v.detach().clone() for k, v in model.state_dict().items()}
        deltas = []
        for c in chosen:
            x, y = clients[c]
            model.load_state_dict(start)
            opt = torch.optim.SGD(model.parameters(), lr=lr)
            model.train()
            for _ in range(local_steps):
                i = torch.randint(len(x), (min(batch, len(x)),), generator=g)
                loss = F.cross_entropy(model(x[i]), y[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
            delta = {k: v.detach() - start[k] for k, v in model.state_dict().items()}
            if clip is not None:
                norm = math.sqrt(sum(float(d.pow(2).sum()) for d in delta.values()))
                delta = {k: d * min(1.0, clip / (norm + 1e-12)) for k, d in delta.items()}
            deltas.append(delta)
        avg = {k: sum(d[k] for d in deltas) / len(deltas) for k in start}
        if clip is not None and sigma > 0:
            avg = {k: v + torch.randn(v.shape, generator=g) * sigma * clip / len(deltas) for k, v in avg.items()}
        model.load_state_dict({k: start[k] + avg[k] for k in start})
        model.eval()
        if on_round:
            on_round(r, model)
    return model


def _records_settings(sigma, epochs, clip, lr, batch, secrets, dedup, seed, where) -> dict:
    return {"sigma": sigma, "epochs": epochs, "clip": clip, "lr": lr, "batch": batch,
            "secrets": [list(s) for s in secrets], "dedup": dedup, "seed": seed, "where": where}


def _records_stem(settings: dict) -> str:
    import inspect

    from lab import privacy_attacks
    from lab.runcache import fingerprint

    code = [inspect.getsource(f) for f in (per_example_grads, clip_and_sum, dp_step, poisson_batches, lm_batch,
                                           dp_finetune, _train_records)]
    return "saf-dp-" + fingerprint(privacy_attacks._stem({"split": "first", "epochs": 0, "secrets": [],
                                                          "dedup": False, "seed": 0}),
                                   code, sorted(settings.items()), torch.__version__)


def records_steps(epochs: float, secrets=(), dedup=False, batch: int = 32) -> int:
    """The number of DP-SGD steps that make `epochs` passes, in expectation, over the members and secrets."""
    from lab.privacy_attacks import training_texts

    return math.ceil(epochs * len(training_texts("first", secrets, dedup)) / batch)


def _train_records(settings: dict) -> None:
    import time

    from lab.base_model import base_model
    from lab.privacy_attacks import encode_lines, training_texts
    from lab.runcache import atomic_json, atomic_save, cache_dir

    torch.set_num_threads(1)
    model, tok = base_model("small")
    seqs, end = encode_lines(tok, training_texts("first", settings["secrets"], settings["dedup"]))
    steps = records_steps(settings["epochs"], settings["secrets"], settings["dedup"], settings["batch"])
    begin = time.perf_counter()
    dp_finetune(model, seqs, steps, settings["clip"], settings["sigma"], settings["lr"], settings["batch"],
                settings["seed"], end, settings["where"])
    stem = _records_stem(settings)
    atomic_save(model.state_dict(), cache_dir() / f"{stem}.pt")
    atomic_json({**settings, "steps": steps, "n": len(seqs), "seconds": time.perf_counter() - begin},
                cache_dir() / f"{stem}.json")


def private_records(sigma: float, epochs: float = 16, clip: float = 1.0, lr: float = 1e-3, batch: int = 32,
                    secrets=(), dedup=False, seed: int = 1, where: str = "example"):
    """(GPT, tok): SMALL fine-tuned by DP-SGD on lab.privacy_attacks' members (and planted secrets), Poisson
    sampling at batch / n, noise multiplier sigma, clip per example. Cached; ch. 11's attacks apply unchanged."""
    from lab.base_model import base_model
    from lab.runcache import cached_run

    settings = _records_settings(sigma, epochs, clip, lr, batch, secrets, dedup, seed, where)
    stem = _records_stem(settings)
    path = cached_run(stem, [sys.executable, "-m", "lab.dp", json.dumps(settings)]) / stem
    model, tok = base_model("small")
    model.load_state_dict(torch.load(path.with_suffix(".pt"), weights_only=True))
    return model.eval(), tok


def records_epsilon(sigma: float, epochs: float = 16, secrets=(), dedup=False, batch: int = 32,
                    delta: float = 1e-5) -> float:
    """The accountant's epsilon for private_records with the same settings (infinite when sigma is 0)."""
    from lab.privacy_attacks import training_texts

    if sigma == 0:
        return math.inf
    n = len(training_texts("first", secrets, dedup))
    return rdp_epsilon(batch / n, sigma, records_steps(epochs, secrets, dedup, batch), delta)[0]


if __name__ == "__main__":
    _train_records(json.loads(sys.argv[1]))
