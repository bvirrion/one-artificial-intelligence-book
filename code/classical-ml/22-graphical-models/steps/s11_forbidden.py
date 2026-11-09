import numpy as np
import s10_viterbi as hmm

# A three-state casino: fair, loaded towards 6, loaded towards 1. A loaded die must go back to the fair one
# before the other loaded die comes out: the transitions between the two loaded dice are forbidden (zero).
hmm.START = np.array([0.8, 0.1, 0.1])  # the functions read the module's tables, so we replace them
hmm.A = np.array([[0.5, 0.25, 0.25], [0.2, 0.8, 0.0], [0.2, 0.0, 0.8]])
hmm.B = np.array([[1 / 6] * 6, [0.1] * 5 + [0.5], [0.5] + [0.1] * 5])

rng = np.random.default_rng(0)
z = [0]
for _ in range(1999):
    z.append(rng.choice(3, p=hmm.A[z[-1]]))
z = np.array(z)
x = np.array([rng.choice(6, p=hmm.B[s]) for s in z])
with np.errstate(divide="ignore"):  # log 0 = -inf for the forbidden transitions, as it should be
    path, _ = hmm.viterbi(x)
per_roll = hmm.posterior(x)[0].argmax(1)
for name, s in (("most probable state per roll", per_roll), ("Viterbi path", path)):
    bad = np.flatnonzero(hmm.A[s[:-1], s[1:]] == 0)
    print(f"{name}: right for {np.mean(s == z):.3f} of rolls; forbidden transitions used {len(bad)}")
t = np.flatnonzero(hmm.A[per_roll[:-1], per_roll[1:]] == 0)[0]
print(f"rolls {t - 2} to {t + 3}:", "".join(str(f + 1) for f in x[t - 3:t + 3]))
for name, s in (("per roll", per_roll), ("Viterbi", path), ("true", z)):
    print(f"{name:>16s}:", "".join("F61"[k] for k in s[t - 3:t + 3]))
