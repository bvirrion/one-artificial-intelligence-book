import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(0)
table = nn.Embedding(num_embeddings=5, embedding_dim=3)
ids = torch.tensor([[0, 3, 3], [4, 1, 0]])
vectors = table(ids)
print(f"ids {tuple(ids.shape)} -> vectors {tuple(vectors.shape)}")
print("vector of id 3:", [round(v, 4) for v in vectors[0, 1].tolist()])
print("row 3 of the table:", [round(v, 4) for v in table.weight[3].tolist()])

one_hot = F.one_hot(ids, num_classes=5).float()  # (2, 3, 5)
gap = (one_hot @ table.weight - vectors).abs().max()
print(f"one-hot @ table against the lookup: {gap:.1e}")

vectors.sum().backward()
print("gradient row sums:", table.weight.grad.sum(dim=1).tolist())
