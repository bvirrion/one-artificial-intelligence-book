"""Exercise 3: strict=False forgives a missing or extra key, not a tensor of the wrong shape."""
import torch
from lab.nets import small_resnet

source = small_resnet(1, num_classes=5).state_dict()  # with its 5-class head
target = small_resnet(1, num_classes=3)
try:
    target.load_state_dict(source, strict=False)
except RuntimeError as error:
    print(str(error).strip().splitlines()[-1].strip())
kept = {k: v for k, v in source.items() if v.shape == target.state_dict()[k].shape}
result = target.load_state_dict(kept, strict=False)
print(f"after dropping mismatched shapes: missing {result.missing_keys}, unexpected {result.unexpected_keys}")
print("loaded equal:", all(torch.equal(target.state_dict()[k], v) for k, v in kept.items()))
