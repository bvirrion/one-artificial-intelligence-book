"""Exercise 8: the replay's rule, ``moves by more than 10 %'', on ticket 5's number
(fraud passed in a week) for 11 pairs of normal weeks; and the tolerance their spread
would give."""
import debugging as D
import numpy as np

o, model, t = D.deploy()
s = model.predict_proba(D.pipeline(o))[:, 1]
pairs = [(w, w + 7) for w in range(182, 259, 7)]
ratio = np.array([D.measure(5, o, s, D.days(o, b, b + 6), t)
                  / D.measure(5, o, s, D.days(o, a, a + 6), t) for a, b in pairs])
print("week pairs: " + " ".join(f"{r:.2f}" for r in ratio))
print(f"moved by more than 10 %: {(abs(ratio - 1) > 0.1).sum()} of {len(ratio)}")
logs = np.log(ratio)
print(f"sd of log ratio {logs.std(ddof=1):.2f}; two of them: x{np.exp(2 * logs.std(ddof=1)):.2f}; "
      f"ticket 5: x{6594 / 2665:.2f}")
