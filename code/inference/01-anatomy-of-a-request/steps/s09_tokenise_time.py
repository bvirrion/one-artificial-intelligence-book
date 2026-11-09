import time

import torch
from lab.base_model import base_model

model, tok = base_model()
text = "The old house stood at the end of the lane. " * 5


def median_ms(f, repeats=21):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        times.append(1000 * (time.perf_counter() - start))
    return sorted(times)[repeats // 2]


ids = tok.encode(text)
x = torch.tensor([ids])
encode = median_ms(lambda: tok.encode(text))
decode = median_ms(lambda: tok.decode(ids))
one_token = median_ms(lambda: tok.decode(ids[-1:]))
with torch.no_grad():
    forward = median_ms(lambda: model(x))
print(f"{len(ids)} tokens. encode {encode:.3f} ms, decode {decode:.3f} ms, decode one token {one_token:.4f} ms")
print(f"one forward pass over them {forward:.2f} ms: encoding is {100 * encode / forward:.1f}% of one forward")
