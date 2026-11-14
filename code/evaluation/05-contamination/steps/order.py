"""The ordering test of ch. 5, after Oren et al. (2023): shards of adjacent items, each
read in the file's order and in shuffled orders."""

import numpy as np
import torch
from leak import conversation


@torch.no_grad()
def log_likelihood(model, seqs: list[list[int]]) -> np.ndarray:
    """The log-likelihood of each token sequence (all of the same length), in nats."""
    x = torch.tensor(seqs)
    logp = torch.log_softmax(model(x[:, :-1]), dim=-1)
    return logp.gather(-1, x[:, 1:, None])[..., 0].sum(dim=1).numpy()


def shard_stats(lab_model, items, size=4, shuffles=50, seed=0) -> np.ndarray:
    """Per shard: log-likelihood in the file's order minus its mean over shuffled orders."""
    rng, out = np.random.default_rng(seed), []
    for start in range(0, len(items), size):
        convs = [conversation(lab_model.tok, it) for it in items[start:start + size]]
        orders = [range(len(convs))] + [rng.permutation(len(convs)) for _ in range(shuffles)]
        seqs = [sum((convs[i] for i in order), []) for order in orders]
        ll = log_likelihood(lab_model.model, seqs)
        out.append(ll[0] - ll[1:].mean())
    return np.array(out)
