from collections import Counter

import numpy as np
from s02_baseline import TRAIN


def e_step(sents, start, A, B):
    """Scaled forward-backward on each sentence: expected counts, the log-likelihood, each token's likeliest state."""
    n_start, n_trans, n_emit, loglik, states = np.zeros_like(start), np.zeros_like(A), np.zeros_like(B), 0.0, []
    for x in sents:
        T, K = len(x), len(start)
        alpha, beta, c = np.empty((T, K)), np.ones((T, K)), np.empty(T)
        for t in range(T):
            a = (start if t == 0 else alpha[t - 1] @ A) * B[:, x[t]]
            c[t] = a.sum()
            alpha[t] = a / c[t]
        for t in range(T - 2, -1, -1):
            beta[t] = A @ (B[:, x[t + 1]] * beta[t + 1]) / c[t + 1]
        gamma = alpha * beta
        n_start += gamma[0]
        n_trans += (alpha[:-1, :, None] * A * (B[:, x[1:]].T * beta[1:])[:, None, :] / c[1:, None, None]).sum(0)
        np.add.at(n_emit.T, x, gamma)
        loglik += np.log(c).sum()
        states += gamma.argmax(1).tolist()
    return n_start, n_trans, n_emit, loglik, states


def many_to_one(states, gold):
    """Name each state by the gold tag it most often sits on, then score: the usual measure without labels."""
    best = {s: Counter(g for s2, g in zip(states, gold, strict=True) if s2 == s).most_common(1)[0][0]
            for s in set(states)}
    return float(np.mean([best[s] == g for s, g in zip(states, gold, strict=True)])), best


if __name__ == "__main__":
    sents = TRAIN[:2900]  # about 30 000 tokens; the tags are kept aside, only to score at the end
    vocab = {w: i for i, w in enumerate(sorted({w for s in sents for w, _ in s}))}
    xs = [np.array([vocab[w] for w, _ in s]) for s in sents]
    gold = [t for s in sents for _, t in s]
    K, rng = 12, np.random.default_rng(0)  # as many hidden states as there are tags
    start, A, B = np.full(K, 1 / K), rng.dirichlet(np.ones(K), K), rng.dirichlet(np.ones(len(vocab)), K)
    history = []
    for _ in range(40):
        n_start, n_trans, n_emit, ll, states = e_step(xs, start, A, B)
        history.append(ll)
        start, A = n_start / n_start.sum(), n_trans / n_trans.sum(1, keepdims=True)
        B = n_emit / n_emit.sum(1, keepdims=True)
    rises = all(b >= a - 1e-6 for a, b in zip(history, history[1:], strict=False))
    print(f"{len(gold)} tokens, {len(vocab)} words, 40 iterations;"
          f" log-likelihood {history[0]:.0f} -> {history[-1]:.0f}, never fell: {rises}")
    share = lambda labels: " ".join(f"{c / len(gold):.2f}" for _, c in Counter(labels).most_common(6))  # noqa: E731
    print(f"six largest shares of tokens: by state {share(states)}; by gold tag {share(gold)}")
    score, names = many_to_one(states, gold)
    print(f"many-to-one accuracy {score:.3f}; states named:", ", ".join(sorted(names.values())))
    for s in range(3):
        top = set(np.argsort(-B[s])[:6].tolist())
        words = sorted(w for w, i in vocab.items() if i in top)
        print(f"state {s}, named {names.get(s)}: its six likeliest words", words)
