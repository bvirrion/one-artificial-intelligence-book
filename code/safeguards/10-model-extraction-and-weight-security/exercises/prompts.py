"""Exercise 1: how many prompts the width needs. The number of singular values of the centred answers above 1e-7
of the largest (the float32 noise floor is near 1e-8), for 50 to 300 prompts on BASE (d = 128)."""
import _path  # noqa: F401
import api
import torch
from lab.base_model import base_model

model, _ = base_model("base")
for n in (50, 100, 127, 128, 129, 130, 300):
    s = torch.linalg.svdvals(api.centred(api.API(model)(api.prompts(n))))
    print(f"{n:>4} prompts: {int((s > 1e-7 * s[0]).sum()):>3} singular values above the floor")
