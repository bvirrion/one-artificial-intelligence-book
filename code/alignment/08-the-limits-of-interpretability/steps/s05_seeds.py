import torch
import torch.nn.functional as F
from dicts import dictionary
from scipy.optimize import linear_sum_assignment

one, two = dictionary(seed=1), dictionary(seed=2)  # same data, same settings, other seed
cos = (F.normalize(one.W_dec, dim=1) @ F.normalize(two.W_dec, dim=1).T).detach()  # 1024 x 1024
rows, cols = linear_sum_assignment(cos.numpy(), maximize=True)  # one partner each
matched = cos[rows, cols]
nearest = cos.max(1).values  # without the one-to-one constraint
print("decoder cosine with its partner in the second dictionary")
print("threshold   matched one to one   nearest, any")
for t in (0.9, 0.7, 0.5):
    print(f"{t:9.1f}   {(matched > t).float().mean():18.3f}   {(nearest > t).float().mean():12.3f}")
chosen = torch.randperm(1024, generator=torch.Generator().manual_seed(0))[:10]  # chapter 6's ten
print("chapter 6's ten features:", [round(matched[j].item(), 2) for j in chosen.tolist()])
