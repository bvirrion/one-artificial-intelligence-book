"""The dispatch keys of a call: the keys its tensors carry, plus the thread's included keys,
less its excluded ones. The highest of them chooses the first kernel to run."""
import torch

C = torch._C


def call_keys(*tensors):
    keys = C._dispatch_keys(tensors[0])
    for t in tensors[1:]:
        keys = keys | C._dispatch_keys(t)
    return (keys | C._dispatch_tls_local_include_set()) - C._dispatch_tls_local_exclude_set()


def show(label, *tensors):
    keys = call_keys(*tensors)
    print(f"{label}: first {keys.highestPriorityTypeId().name}")
    print(f"    {str(keys).removeprefix('DispatchKeySet(').removesuffix(')')}")


plain, weight = torch.ones(3), torch.ones(3, requires_grad=True)
print(f"tensor keys: {str(C._dispatch_keys(plain))}")
show("plain + plain", plain, plain)
show("plain + weight", plain, weight)
with torch.no_grad():
    show("plain + weight, no_grad", plain, weight)
with torch.inference_mode():
    made_here = torch.ones(3)
    show("plain + weight, inference_mode", plain, weight)
    show("inference tensors, inference_mode", made_here, made_here)
with torch.autocast("cpu"):
    show("plain + plain, autocast", plain, plain)
print(f"inference tensor keys: {str(C._dispatch_keys(made_here))}")
