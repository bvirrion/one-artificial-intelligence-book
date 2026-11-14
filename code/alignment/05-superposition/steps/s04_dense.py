import torch
from toy import Toy, features, train

importance = 0.9 ** torch.arange(20.0)  # feature 0 matters most
model = Toy(instances=1, n=20, m=5)
loss = train(model, sparsity=0.0, importance=importance)
norms = model.W.detach().norm(dim=1)[0]
print(f"dense features, importance 0.9^i: loss {loss.item():.3f}")
print("norm of each feature's column:")
print(" ".join(f"{v:.2f}" for v in norms))
x = features(1, 20, 20_000, 0.0, torch.Generator().manual_seed(1))[0] * importance.sqrt()
values, vectors = torch.linalg.eigh(torch.cov(x.T))  # PCA of the importance-weighted data
top = vectors[:, -5:]  # the five directions of largest variance
print("PCA's top five directions are features:", sorted(top.abs().argmax(0).tolist()))
basis = torch.linalg.qr(model.W.detach()[0].T).Q  # (20, 5): the features W can represent
print("share of each of features 0-6 inside W's row space:",
      " ".join(f"{v:.2f}" for v in (basis[:7] ** 2).sum(1)))
