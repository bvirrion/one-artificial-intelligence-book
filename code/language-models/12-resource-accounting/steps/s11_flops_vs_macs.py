import torch
from lab.base_model import BASE
from lab.gpt import GPT
from torch.utils.flop_counter import FlopCounterMode


def hooked_macs(model, x):
    """Multiply-adds of every nn.Linear, counted by forward hooks: in_features x out_features per token."""
    total = []

    def hook(module, inputs, output):
        total.append(inputs[0].numel() // module.in_features * module.in_features * module.out_features)

    handles = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, torch.nn.Linear)]
    model(x)
    for handle in handles:
        handle.remove()
    return sum(total)


model = GPT(BASE)
x = torch.zeros(1, 128, dtype=torch.long)
with FlopCounterMode(display=False) as counter:
    model(x)
flop_count, mac_count = counter.get_total_flops(), hooked_macs(model, x)
print(f"FlopCounterMode, FLOPs:       {flop_count:,}")
print(f"hooks on nn.Linear, MACs:     {mac_count:,}")
print(f"ratio {flop_count / mac_count:.3f}; as FLOPs the hooks count {2 * mac_count:,}, "
      f"missing {flop_count - 2 * mac_count:,} ({(flop_count - 2 * mac_count) / flop_count:.1%})")
