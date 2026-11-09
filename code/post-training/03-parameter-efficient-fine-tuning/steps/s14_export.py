import torch
from lab.base_model import SMALL, base_model
from lab.gpt import GPT
from lab.lora import add_lora, merge_lora

torch.set_num_threads(1)
model, tok = base_model("small")
add_lora(model, r=4, alpha=8.0)
with torch.no_grad():
    for p in model.parameters():
        if p.requires_grad:
            p.add_(0.05)  # stands in for a trained adapter
merge_lora(model)
state = {k.replace(".linear.", "."): v for k, v in model.state_dict().items()
         if not k.endswith((".A", ".B"))}
plain = GPT(SMALL)
plain.load_state_dict(state)
ids = torch.tensor([tok.encode("The river runs into the sea")])
with torch.no_grad():
    print("plain model loaded; largest logit difference "
          f"{(plain(ids) - model(ids)).abs().max().item():.2e}")
adapter = [v for k, v in model.state_dict().items() if k.endswith((".A", ".B"))]
print(f"a merged copy: {sum(v.numel() for v in state.values()):,} numbers; the adapter alone: "
      f"{sum(v.numel() for v in adapter):,}")
