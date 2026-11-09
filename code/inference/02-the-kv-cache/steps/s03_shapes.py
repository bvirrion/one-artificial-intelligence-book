import torch
from lab.base_model import base_model

model, tok = base_model()
ids = torch.tensor([tok.encode("The old house stood at the end of the")])
attention = model.blocks[0].attention

with torch.no_grad():
    x = model.blocks[0].norm1(model.token(ids) + model.position(torch.arange(ids.shape[1])))
    full = attention(x)  # every position at once, as in training
    k = attention.split(attention.key(x[:, :13]))  # the cache after a prompt of 13 tokens
    v = attention.split(attention.value(x[:, :13]))
    for t in range(13, ids.shape[1]):  # then one position at a time
        k = torch.cat([k, attention.split(attention.key(x[:, t:t + 1]))], dim=2)
        v = torch.cat([v, attention.split(attention.value(x[:, t:t + 1]))], dim=2)
        q = attention.split(attention.query(x[:, t:t + 1]))
        weights = (q @ k.transpose(-2, -1) / attention.head_d**0.5).softmax(dim=-1)
        row = attention.out((weights @ v).transpose(1, 2).reshape(1, 1, -1))
        print(f"t={t}: k {tuple(k.shape)}, difference from the full pass {(full[:, t] - row[:, 0]).abs().max():.1e}")
