import torch
from lab.data import load_sample
from torch import nn

tok, _ = load_sample()
ids = torch.tensor(tok.encode("The light of the star"))
print([tok.token_text(i) for i in ids.tolist()])

torch.manual_seed(0)
torch.set_printoptions(precision=2, sci_mode=False)
embed = nn.Embedding(tok.vocab_size, 4)
x = embed(ids).detach()
T, d = x.shape
print("x has shape", x.shape)

avg = torch.zeros(T, d)
for t in range(T):
    avg[t] = x[: t + 1].mean(dim=0)
print(avg)

scores = torch.zeros(T, T)
future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(future, float("-inf"))
print(scores)
w = scores.softmax(dim=1)
print(w)
print("same as the loop:", torch.allclose(w @ x, avg))
