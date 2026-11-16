"""Exercise 6: in the shop with nothing wrong, how often is a week's fraud passed more
than twice the week before, and how often is it outside the 12 weeks before it?"""
import debugging as D
import numpy as np

o, model, t = D.deploy()
block = model.predict_proba(D.pipeline(o))[:, 1] >= t
fraud = (o.is_fraud == 1).to_numpy()
loss = np.array([((o.amount + 15)[D.days(o, w, w + 6) & ~block & fraud]).sum()
                 for w in range(182, 358, 7)])
print(f"{len(loss)} weeks from day 182: mean ${loss.mean():,.0f}, sd ${loss.std(ddof=1):,.0f}")
double = (loss[1:] > 2 * loss[:-1]).sum()
print(f"weeks more than twice the week before: {double} of {len(loss) - 1}")
out = 0
for i in range(12, len(loss)):
    ref = loss[i - 12:i]
    out += abs(loss[i] - ref.mean()) > 2 * ref.std(ddof=1)
print(f"weeks outside mean +- 2 sd of the 12 before: {out} of {len(loss) - 12}")
