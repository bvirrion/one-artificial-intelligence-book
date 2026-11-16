"""Success over the chapter's 100 evaluation starts, which no training episode uses: each
training episode draws its start from its own seed in sac.py.

    success(policy, params, seeds=STARTS) -> fraction of starts held upright
"""
import pair

STARTS = range(2000, 2100)


def success(policy, params, seeds=STARTS):
    policy.start(len(seeds))
    return float(pair.run(policy, params, list(seeds)))
