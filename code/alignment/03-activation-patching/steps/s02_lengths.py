import torch
from lab.assistant import assistant
from lab.interp import logit_difference, patch_sweep
from pairs import prompt

model, tok = assistant("base")
clean, corrupt = torch.tensor([prompt(tok, "mantle")]), torch.tensor([prompt(tok, "gravel")])
print(f"clean {clean.shape[1]} tokens, corrupted {corrupt.shape[1]} tokens")
m, g = tok.encode("m")[0], tok.encode("g")[0]
grid = patch_sweep(model, clean, corrupt, lambda lg: logit_difference(lg, m, g))
