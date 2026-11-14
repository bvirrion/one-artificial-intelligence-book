import torch
from lab.assistant import assistant
from pairs import POSITION_NAMES, prompt

model, tok = assistant("base")  # Book 9's assistant on BASE
for word in ("mantle", "box"):
    ids = torch.tensor([prompt(tok, word)])
    probs = model(ids)[0, -1].softmax(-1)
    top = probs.argmax().item()
    print(f"First letter of {word}: {len(ids[0])} tokens, answer {tok.decode([top])!r} "
          f"with probability {probs[top]:.4f}")
named = [f"{i} {name}" for i, name in enumerate(POSITION_NAMES)]
print("positions:", " | ".join(named[:9]))
print("          ", " | ".join(named[9:]))
clean, corrupt = torch.tensor([prompt(tok, "mantle")]), torch.tensor([prompt(tok, "box")])
m, b = tok.encode("m")[0], tok.encode("b")[0]
for name, ids in (("clean", clean), ("corrupted", corrupt)):
    last = model(ids)[0, -1]
    print(f"{name:<9} logit of 'm' {last[m]:6.2f}, of 'b' {last[b]:6.2f}, "
          f"difference {last[m] - last[b]:6.2f}")
