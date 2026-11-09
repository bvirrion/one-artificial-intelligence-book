import torch
from lab.assistant import accept, acceptance, assistant_weights
from lab.base_model import base_model

# Mutant 3: the weights were saved from a wrapper, so every key starts with "model.", and the
# server loads them with strict=False to tolerate keys it does not know.
state = {f"model.{k}": v for k,
         v in torch.load(assistant_weights("base"), weights_only=True).items()}
model, tok = base_model("base")
result = model.load_state_dict(state, strict=False)
print(f"loaded without error: {len(result.missing_keys)} keys missing, "
      f"{len(result.unexpected_keys)} unexpected")
print("mutant 3, the base model served silently:")
accept(acceptance(model.eval(), tok))
