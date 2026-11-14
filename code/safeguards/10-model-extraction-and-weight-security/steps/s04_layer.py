import api
import torch
from lab.base_model import base_model

model, _ = base_model("base")
rows = api.centred(api.API(model)(api.prompts(300)))
_, _, vh = torch.linalg.svd(rows, full_matrices=False)
found = vh[:128].T  # 528 x 128: the top 128 right singular vectors
head = model.head.weight.detach().double()  # the true last layer, for checking only
head = head - head.mean(0, keepdim=True)  # centred over the vocabulary, as the answers are
torch.manual_seed(0)
for name, basis in (("recovered", found), ("random", torch.randn(528, 128).double())):
    g = torch.linalg.lstsq(basis, head).solution  # the best 128 x 128 change of basis
    error = (basis @ g - head).norm() / head.norm()
    print(f"{name:<10} basis: head = basis @ G, relative error {error:.2e},",
          f"G's condition number {torch.linalg.cond(g):,.0f}")
