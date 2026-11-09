import torch
from lab.base_model import SMALL, base_model
from lab.gpt import GPT
from lab.lora import add_lora

torch.set_num_threads(1)
model, tok = base_model("small")
add_lora(model, r=4, alpha=8.0)
with torch.no_grad():
    for p in model.parameters():
        if p.requires_grad:
            p.add_(0.05)  # stands in for a trained adapter
plain = GPT(SMALL)
try:
    plain.load_state_dict(model.state_dict())
except RuntimeError as error:
    for line in str(error).splitlines()[:3]:
        print(line.strip()[:110] + (" ..." if len(line.strip()) > 110 else ""))
    raise SystemExit(1) from None
