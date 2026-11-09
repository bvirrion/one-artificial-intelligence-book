import numpy as np
import torch

a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
copied = torch.tensor(a)
shared = torch.as_tensor(a)
also_shared = torch.from_numpy(a)

a[0] = 100.0
print("torch.tensor     ", copied.tolist())
print("torch.as_tensor  ", shared.tolist())
print("torch.from_numpy ", also_shared.tolist())

also_shared[1] = -1.0
print("numpy array now  ", a.tolist())
