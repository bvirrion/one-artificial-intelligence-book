import numpy as np
import torch
from lab.micro import Linear, Tensor, manual_seed

torch.manual_seed(0)
square = torch.nn.Linear(4, 4).double()
weight, bias = square.weight.detach().numpy(), square.bias.detach().numpy()
manual_seed(0)
ours = Linear(4, 4)
ours.load_state_dict({"weight": weight.T, "bias": bias})
probe = np.ones((1, 4))
gap = np.abs(ours(Tensor(probe)).data - square(torch.tensor(probe)).detach().numpy()).max()
print(f"square, columns for rows: no error, output off by {gap:.3f}")

wide = torch.nn.Linear(4, 8).double()
ours = Linear(4, 8)
ours.load_state_dict({"weight": wide.weight.detach().numpy().T, "bias": wide.bias.detach().numpy()})
