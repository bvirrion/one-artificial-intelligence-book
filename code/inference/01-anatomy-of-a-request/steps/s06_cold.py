import time

start = time.perf_counter()
import torch  # noqa: E402
from lab.base_model import base_model  # noqa: E402

model, tok = base_model()
ids = torch.tensor([tok.encode("The old house stood at the end of the lane. " * 6)[:64]])
print(f"import and load: {1000 * (time.perf_counter() - start):.0f} ms")

with torch.no_grad():
    for call in range(1, 11):
        start = time.perf_counter()
        model(ids)
        print(f"call {call:2d}: {1000 * (time.perf_counter() - start):.2f} ms")
