import numpy as np


def target_logprobs(logp, targets):
    """logp: (N, V) log-probabilities; targets: (N,) token ids. Return the N
    values logp[i, targets[i]] with paired integer indices: O(N) memory."""
    return logp[np.arange(len(targets)), targets]


def nll(logp, targets):
    return -target_logprobs(logp, targets).mean()
