"""The logged position as a feature in training, set to the first position when ranking."""
import numpy as np
import rkit as K
from sklearn.linear_model import LogisticRegression

mean, std = K.flat(K.x).mean(axis=0), K.flat(K.x).std(axis=0)  # standardised: the fit is well conditioned
onehot = np.zeros((len(K.users), K.PAGE, K.PAGE - 1))
onehot[:, np.arange(1, K.PAGE), np.arange(K.PAGE - 1)] = 1  # positions 2 to 10; position 1 is all zeros
z = (K.x[:, :K.PAGE] - mean) / std
model = LogisticRegression(max_iter=1_000).fit(K.flat(np.concatenate([z, onehot], axis=-1)), K.click.ravel())
naive = LogisticRegression(max_iter=1_000).fit(K.flat(z), K.click.ravel())
coef = model.coef_[0]
at_one = K.flat((K.test_x - mean) / std) @ coef[:len(K.NAMES)]  # every candidate ranked as if shown first
print("position coefficients, 2 to 10: " + " ".join(f"{c:.2f}" for c in coef[len(K.NAMES):]))
print(f"svd score coefficient per standard deviation: without the position {naive.coef_[0][0]:.2f}, "
      f"with it {coef[0]:.2f}")
print("nDCG at 10")
for name, score in (("logged clicks", K.scored(K.LogisticRegression(max_iter=1_000).fit(K.flat(K.x[:, :K.PAGE]),
                                                                                         K.click.ravel()))),
                    ("position as a feature", at_one.reshape(K.test_cand.shape)),
                    ("logged clicks, IPW", K.scored(K.ipw()))):
    print(f"  {name:22s} {K.ndcg(score):.4f}")
