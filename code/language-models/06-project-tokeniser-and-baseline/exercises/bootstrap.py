"""The weekend problem: a confidence interval for each rung of the ladder, from slices of validation."""
import numpy as np
from lab.baseline import _backoff, _counts, _mixture, fit_backoff, fit_weights
from lab.corpus import load_text
from lab.data import DATA
from lab.tokenizer import Tokenizer
from lab.trainer import split

tok = Tokenizer.load(DATA / "merges_512.json")
tokens = np.array(tok.encode(load_text("sample")))
train, val = map(np.asarray, split(tokens))
p3 = _mixture(train, val, 3, 512, 0.1)
w = fit_weights(train, 3, 512)
n, a = fit_backoff(train, 512)
tables = [_counts(train, val, m, 512) for m in range(1, n + 1)]
rungs = {
    "unigram": -np.log(_mixture(train, val, 1, 512, 0.1)[:, 0]),
    "bigram": -np.log(_mixture(train, val, 2, 512, 0.1)[:, -1]),
    "3-gram mixture": -np.log(p3 @ np.array(w)),
    "back-off": -np.log(_backoff(tables, a, 512)),
}
print(f"back-off order {n}, strength {a}; validation has {len(val)} tokens")
rng = np.random.default_rng(0)
for size in (200, 2000):
    print(f"slices of {size} tokens")
    for name, loss in rungs.items():
        blocks = loss[len(loss) % size :].reshape(-1, size).mean(axis=1)
        draws = rng.choice(blocks, size=(2000, len(blocks))).mean(axis=1)
        low, high = np.percentile(draws, [2.5, 97.5])
        interval = f"95% interval {low:.3f} to {high:.3f}"
        print(f"  {name:15} {loss.mean():.3f}  {interval}, {len(blocks)} blocks")
gap = rungs["3-gram mixture"][-len(rungs["back-off"]) :] - rungs["back-off"]
blocks = gap[len(gap) % 200 :].reshape(-1, 200).mean(axis=1)
draws = rng.choice(blocks, size=(2000, len(blocks))).mean(axis=1)
low, high = np.percentile(draws, [2.5, 97.5])
print(f"mixture minus back-off: {gap.mean():.3f}, interval {low:.3f} to {high:.3f}")
