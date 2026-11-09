"""KL from two libraries, each called with the data first and the model second."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import entropy

p = np.array([0.5, 0.5])
for heads in (0.6, 0.9, 0.99):
    q = np.array([heads, 1 - heads])
    by_scipy = entropy(p, q, base=2)
    by_torch = F.kl_div(torch.tensor(np.log(p)), torch.tensor(q), reduction="sum").item() / np.log(2)
    print(f"q = {heads:4.2f} heads: scipy {by_scipy:.4f}   torch {by_torch:.4f} bits")
