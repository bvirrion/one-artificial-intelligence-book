import math

import torch
from torch import nn

torch.manual_seed(0)
T, d = 5, 8
x = torch.randn(T, d)  # five tokens, one vector of 8 numbers each
query = nn.Linear(d, d, bias=False)  # what a token is looking for
key = nn.Linear(d, d, bias=False)  # what a token offers
value = nn.Linear(d, d, bias=False)  # what a token passes on when chosen

q, k, v = query(x), key(x), value(x)
scores = q @ k.T / math.sqrt(d)  # scores[t, s]: token t's query against token s's key
weights = torch.softmax(scores, dim=1)  # one row per query, summing to 1
out = weights @ v  # each token's output: a weighted mean of every token's value

print("x", tuple(x.shape), "q", tuple(q.shape), "scores", tuple(scores.shape))
print("out", tuple(out.shape))
print("row sums of the weights:", [round(s, 4) for s in weights.sum(1).tolist()])
print("weights of token 0 over the five tokens:", [round(w, 3) for w in weights[0].tolist()])
