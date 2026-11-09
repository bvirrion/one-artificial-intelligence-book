"""Weekend problem: the cost of a lost message. Break-even thresholds, on raw and on rescaled posteriors."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s01_messages import make_messages  # noqa: E402
from s03_naive_bayes import train  # noqa: E402
from s04_split import pick, split  # noqa: E402
from s08_logs import score_log  # noqa: E402

RATIOS = (1, 10, 100, 1_000)


def log_odds(model, texts):
    return np.array([score_log(model, m)["spam"] - score_log(model, m)["ham"] for m in texts])


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def costs(p, spam, threshold, ratio):
    flagged = p > threshold
    lost, through = int((flagged & ~spam).sum()), int((~flagged & spam).sum())
    return lost, through, ratio * lost + through


def cheapest(p, spam, ratio):
    candidates = np.concatenate([[0.0], np.sort(p)])
    return min(candidates, key=lambda t: costs(p, spam, t, ratio)[2])


def fit_temperature(z, spam):
    grid = np.linspace(0.5, 5, 451)
    loglik = [np.sum(np.log(np.where(spam, sigmoid(z / t), 1 - sigmoid(z / t)) + 1e-300)) for t in grid]
    return grid[int(np.argmax(loglik))]


if __name__ == "__main__":
    messages, labels = make_messages()
    tr, te = split(len(messages))
    fit_part, validation = tr[:2_500], tr[2_500:]
    model = train(pick(messages, tr), pick(labels, tr))
    early = train(pick(messages, fit_part), pick(labels, fit_part))
    z_test, z_val = log_odds(model, pick(messages, te)), log_odds(early, pick(messages, validation))
    spam_test = np.array([label == "spam" for label in pick(labels, te)])
    spam_val = np.array([label == "spam" for label in pick(labels, validation)])
    p_test, p_val = sigmoid(z_test), sigmoid(z_val)
    print("I.   ratio   break-even threshold   ln ratio")
    for r in RATIOS:
        print(f"     {r:>5}   {r / (r + 1):.4f}                 {np.log(r):.3f}")
    print("II.  ratio   rule: lost through cost   best on test: threshold cost   chosen on validation: cost")
    for r in RATIOS:
        rule = costs(p_test, spam_test, r / (r + 1), r)
        best = cheapest(p_test, spam_test, r)
        val = cheapest(p_val, spam_val, r)
        best_cost = costs(p_test, spam_test, best, r)[2]
        lost, through, val_cost = costs(p_test, spam_test, val, r)
        print(f"     {r:>5}   {rule[0]:>4} {rule[1]:>7} {rule[2]:>5}   {best:.6f} {best_cost:>5}{val_cost:>15}"
              f"   (threshold {val:.4f}: lost {lost}, through {through})")
    between = ((p_test > 0.5) & (p_test < 0.999)).sum()
    print(f"     test posteriors between 0.5 and 0.999: {between}")
    T = fit_temperature(z_val, spam_val)
    q_test = sigmoid(z_test / T)
    print(f"III. temperature fitted on validation: {T:.2f}")
    for name, p in (("raw", p_test), ("rescaled", q_test)):
        low, high = p < 0.01, p > 0.99
        print(f"     {name:>8}: below 0.01 {low.sum()} messages, {spam_test[low].sum()} spam, "
              f"expected {p[low].sum():.1f};  above 0.99 {high.sum()}, {(~spam_test[high]).sum()} not spam, "
              f"expected {(1 - p[high]).sum():.1f}")
    print("IV.  ratio   raw: lost through cost   rescaled: lost through cost")
    for r in RATIOS:
        a, b = costs(p_test, spam_test, r / (r + 1), r), costs(q_test, spam_test, r / (r + 1), r)
        print(f"     {r:>5}   {a[0]:>8} {a[1]:>7} {a[2]:>5}   {b[0]:>13} {b[1]:>7} {b[2]:>5}")
    ham = (~spam_test).sum()
    print(f"     not spam in the test set: {ham}, so 0 lost bounds the rate below {3 / ham:.4f}")
