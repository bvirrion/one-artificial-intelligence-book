import numpy as np
import torch

print("default", torch.get_default_dtype())
print("zeros  ", torch.zeros(2).dtype)
print("1.5    ", torch.tensor(1.5).dtype)
print("[1, 2] ", torch.tensor([1, 2]).dtype)
print("numpy  ", torch.from_numpy(np.zeros(2)).dtype)
print("sum    ", (torch.zeros(2) + torch.from_numpy(np.zeros(2))).dtype)
print("int / 2", (torch.tensor([1, 2]) / 2).dtype)

layer = torch.nn.Linear(2, 1)
layer(torch.from_numpy(np.zeros((1, 2))))
