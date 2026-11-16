"""Exercise 6: when a scoring call times out, the checkout must decide alone. What each choice costs."""
import numpy as np
import service as S

reg = S.registry()
booster, m = reg.load("order-risk", 1)
test = (S.o.day >= 270).to_numpy()
p = booster.predict(S.X[test][m["columns"]])
fraud = S.o.is_fraud.to_numpy()[test]  # the eventual truth
amount = S.o.amount.to_numpy()[test]
t = m["threshold"]
block = p >= t
rng = np.random.default_rng(0)
lost = rng.random(test.sum()) < 0.01  # one call in a hundred times out


def cost(decision):
    return (25 * (decision & (fraud == 0)).sum() + ((amount + 15) * (~decision & (fraud == 1))).sum()) \
        * 1000 / len(decision)


rule = (S.o.amount.to_numpy()[test] > 300) | (S.o.new_device.to_numpy()[test] == 1)  # a fallback rule
print(f"test days: {test.sum():,} orders, {fraud.sum()} frauds; {lost.sum()} calls time out")
print(f"no timeouts:            ${cost(block):7.1f} per 1,000")
print(f"timeouts fail open:     ${cost(np.where(lost, False, block)):7.1f} per 1,000")
print(f"timeouts fail closed:   ${cost(np.where(lost, True, block)):7.1f} per 1,000")
print(f"timeouts use the rule:  ${cost(np.where(lost, rule, block)):7.1f} per 1,000")
print(f"the rule blocks {rule.mean():.1%} of orders and {rule[fraud == 1].mean():.1%} of frauds")
