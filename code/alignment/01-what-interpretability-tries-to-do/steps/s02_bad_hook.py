import torch
from lab.base_model import base_model

model, tok = base_model("base")
ids = torch.tensor([tok.encode("The proof in the coming chap")])
seen = {}


def keep(module, inputs, output):  # called by PyTorch after block 1 runs
    seen["block 1"] = output.detach()
    return output[:, -1]  # keep only the last position


handle = model.blocks[1].register_forward_hook(keep)
with torch.no_grad():
    logits = model(ids)
handle.remove()

x = seen["block 1"]
print("tokens:", [tok.decode([i]) for i in ids[0].tolist()])
print("block 1 writes a tensor of shape", tuple(x.shape))
print("its norm at each position:", [round(v, 1) for v in x[0].norm(dim=-1).tolist()])
nxt = logits[0, -1].softmax(-1)
print(f"next token: {tok.decode([nxt.argmax().item()])!r}, probability {nxt.max():.3f}")
