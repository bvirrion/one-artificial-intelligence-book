"""Exercise 3: the same mislabelled checkpoint, loaded strictly, and a check of the loaded weights against the run."""
import torch
from lab.assistant import assistant_weights
from lab.base_model import base_model
from lab.runcache import fingerprint

saved = torch.load(assistant_weights("base"), weights_only=True)
state = {f"model.{k}": v for k, v in saved.items()}
model, _ = base_model("base")
try:
    model.load_state_dict(state)
except RuntimeError as err:
    print("strict load:", str(err).splitlines()[0])
model.load_state_dict(state, strict=False)


def weights_print(state_dict):
    return fingerprint([v.numpy().tobytes() for _, v in sorted(state_dict.items())])


print("weights of the run:   ", weights_print(saved))
print("weights being served: ", weights_print(model.state_dict()))
