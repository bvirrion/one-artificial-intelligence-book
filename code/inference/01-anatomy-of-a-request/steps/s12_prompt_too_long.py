import torch
from lab.base_model import base_model
from lab.sampling import generate

model, tok = base_model()
ids = torch.tensor([tok.encode("The old house stood at the end of the lane. " * 7)[:129]])
print(f"prompt of {ids.shape[1]} tokens, block size {model.cfg.block_size}")
try:
    with torch.no_grad():
        model(ids)
except IndexError as e:
    print(f"model(ids): IndexError: {e}")

out = generate(model, ids, 4, temperature=0)
print(f"generate(ids, 4): no error, {out.shape[1]} tokens out; each step reads only the last {model.cfg.block_size}")
