"""Exercise 7: for a softmax over the logits of one state, the natural gradient is the advantage, up to a constant."""
import numpy as np

rng = np.random.default_rng(0)
z, q = rng.normal(size=4), rng.normal(size=4)  # logits; action values
p = np.exp(z) / np.exp(z).sum()
adv = q - p @ q
g = p * adv  # gradient of sum_a p_a q_a with respect to the logits
fisher = np.diag(p) - np.outer(p, p)  # singular: adding a constant to every logit changes nothing
natural = np.linalg.pinv(fisher) @ g
print(f"advantages        {adv.round(4)}")
print(f"natural gradient  {natural.round(4)}; minus the advantages: {(natural - adv).round(6)}")
print(f"plain gradient    {g.round(4)}")
