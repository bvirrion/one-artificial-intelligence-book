import os
import tempfile

import torch

x = torch.zeros(1_000_000)
s = x[10:20]
with tempfile.TemporaryDirectory() as tmp:
    torch.save(s, f"{tmp}/slice.pt")
    print("slice:        ", os.path.getsize(f"{tmp}/slice.pt"), "bytes for", s.nbytes, "bytes of numbers")
    torch.save(s.clone(), f"{tmp}/clone.pt")
    print("slice.clone():", os.path.getsize(f"{tmp}/clone.pt"), "bytes")
    loaded = torch.load(f"{tmp}/slice.pt", weights_only=True)
    print("after load, storage still holds", loaded.untyped_storage().nbytes(), "bytes")
    a, b = x[:5], x[3:8]
    torch.save({"a": a, "b": b}, f"{tmp}/two.pt")
    two = torch.load(f"{tmp}/two.pt", weights_only=True)
    two["a"][4] = 7.0
    print("two views saved together still share:", two["b"][1].item())
