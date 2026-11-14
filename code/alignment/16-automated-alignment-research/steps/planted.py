"""Twenty planted features with known rules, given to the explainer as tables of activations,
as if the dictionary had learnt them: twelve rules about one token, eight about two.

    rules(codes, seed=16)              the twenty rules, drawn from the text's statistics
    activation(rule, codes, seed)      0 where the rule does not fire, else 0.5 to 1.5
"""
from collections import Counter

import numpy as np
from explain import match


def rules(codes, seed=16):
    n, cur, prev = len(codes.cur), codes.cur.tolist(), codes.prev.tolist()
    tokens = Counter(cur)
    pairs = Counter((u, t) for u, t in zip(prev, cur, strict=True) if u >= 0)
    common = sorted(t for t, c in tokens.items() if 0.002 * n <= c <= 0.02 * n)
    # two-token windows that no one-token rule can stand for: at most 30 % of either token
    hidden = sorted(p for p, c in pairs.items()
                    if c >= 0.001 * n and c <= 0.3 * min(tokens[p[0]], tokens[p[1]]))
    rng = np.random.default_rng(seed)
    t = [int(x) for x in rng.choice(common, 14, replace=False)]
    out = [("token", frozenset([x])) for x in t[:6]]
    out += [("token", frozenset(t[6:8])), ("token", frozenset(t[8:10]))]
    out += [("after", frozenset([x])) for x in t[10:14]]
    drawn = rng.choice(len(hidden), 8, replace=False)
    out += [("pair", frozenset([hidden[k]])) for k in drawn]
    return out


def activation(rule, codes, seed):
    fires = match(rule, codes.cur, codes.prev)
    return fires * (0.5 + np.random.default_rng(seed).random(len(fires)))
