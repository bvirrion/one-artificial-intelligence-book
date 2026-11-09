import torch
from lab.base_model import base_model

model, tok = base_model()
ids = torch.tensor([tok.encode("The old house stood at the end of the")])
attention = model.blocks[0].attention

with torch.no_grad():
    x = model.blocks[0].norm1(model.token(ids) + model.position(torch.arange(ids.shape[1])))
    full = attention(x)  # every position at once, as in training
    k = attention.split(attention.key(x))  # (1, h, T, d_h): what we would have stored
    v = attention.split(attention.value(x))
    q = attention.split(attention.query(x[:, -1:]))  # only the newest position asks
    weights = (q @ k.transpose(-2, -1) / attention.head_d**0.5).softmax(dim=-1)
    last = attention.out((weights @ v).transpose(1, 2).reshape(1, 1, -1))

print("q", tuple(q.shape), " k", tuple(k.shape), " weights", tuple(weights.shape))
print(f"largest difference from the last row of the full pass: {(full[:, -1] - last[:, 0]).abs().max():.1e}")
