import torch
from lab.base_model import base_model
from lab.lora import add_lora, set_adapter, trainable_share
from lab.sft import example, finetune
from lab.tasks import make_tasks

torch.set_num_threads(1)
model, tok = base_model("small")
before = {name: p.detach().clone() for name, p in model.named_parameters()}
probe = torch.tensor([tok.encode("The river runs into the sea, and the sea")])
with torch.no_grad():
    base_logits = model(probe)

add_lora(model, r=4, alpha=8.0)
trainable, total = trainable_share(model)
print(f"trainable {trainable:,} of {total:,} parameters ({trainable / total:.1%})")
finetune(model, [example(tok, t) for t in make_tasks(3000, seed=101)], steps=100, lr=3e-3,
         seed=1)

changed = [n for n, p in model.named_parameters()
           if n[-2:] not in (".A", ".B")
           and not torch.equal(p, before[n.replace(".linear.", ".")])]
print(f"base parameters changed by training: {len(changed)}")
set_adapter(model, False)
with torch.no_grad():
    print("adapter off: largest change in the logits "
          f"{(model(probe) - base_logits).abs().max().item():.6f}")
