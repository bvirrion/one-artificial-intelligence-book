import torch
from lab.base_model import base_model
from lab.interp import run_with_cache, run_with_patch

model, tok = base_model("base")
ter = tok.encode("ter")[0]
chap = torch.tensor([tok.encode("The proof in the coming chap")])
mapp = torch.tensor([tok.encode("The proof in the coming map")])  # ' m' for ' ch'
CLAIM = "head.0.1 carries ' ch' to the last position, and 'ter' is read from it there"


def p_ter(logits):
    return logits[0, -1].softmax(-1)[ter].item()


_, clean = run_with_cache(model, chap, ["head.0.1", "head.0.2"])
print("claim:", CLAIM)
print(f"  'chap' as it is                             p('ter') {p_ter(model(chap)):.3f}")
print(f"  'chap', head.0.1 zeroed (predict: ~0)       p('ter') "
      f"{p_ter(run_with_patch(model, chap, {'head.0.1': torch.zeros_like})):.3f}")
print(f"  'map' as it is                              p('ter') {p_ter(model(mapp)):.3f}")
for head in ("head.0.1", "head.0.2"):  # write the 'chap' run's value at the last position
    patched = run_with_patch(model, mapp, {head: ([-1], clean[head][:, -1:])})
    guess = "(predict: high)" if head == "head.0.1" else "(predict: ~0)  "
    print(f"  'map', {head} from 'chap' {guess} p('ter') {p_ter(patched):.3f}")
