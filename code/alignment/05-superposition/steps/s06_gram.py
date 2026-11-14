import torch
from toy import Toy, train

importance = 0.9 ** torch.arange(20.0)
model = Toy(instances=1, n=20, m=5)
train(model, sparsity=0.9, importance=importance)
W = model.W.detach()[0]
gram = W.T @ W  # entry (i, j): how much feature j shows up when feature i is read back
print("W^T W, features 0-11 (diagonal: each feature's own size)")
for i in range(12):
    print(f"{i:2d} " + " ".join(f"{v:5.2f}" for v in gram[i, :12]))
off = gram - torch.diag(gram.diag())
stored = W.norm(dim=0) > 0.5
worst = off[stored][:, stored].abs().max()
print(f"largest interference between stored features: {worst:.2f}")
print("biases of features 0-11:", " ".join(f"{v:.2f}" for v in model.b.detach()[0, :12]))
