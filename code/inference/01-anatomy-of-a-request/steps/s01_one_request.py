import time

import torch
from lab.base_model import base_model
from lab.sampling import generate

model, tok = base_model()
prompt = torch.tensor([tok.encode("The old house stood at the end of the")])

start = time.perf_counter()
ids = generate(model, prompt, 100, temperature=0)
seconds = time.perf_counter() - start

new = ids.shape[1] - prompt.shape[1]
print(tok.decode(ids[0, prompt.shape[1]:].tolist()))
print(f"{new} tokens in {seconds:.3f} s: {new / seconds:.0f} tokens per second")
