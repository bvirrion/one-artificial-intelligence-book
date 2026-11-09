import torch
from lab import checks
from lab.gpt import GPT, GPTConfig, init_weights
from lab.modern import GroupedAttention

cfg = GPTConfig(528, 64, 4, 2, 64)
torch.manual_seed(0)
model = GPT(cfg)
before = sum(p.numel() for p in model.parameters())
for block in model.blocks:
    # one key head and one value head, read by all four queries
    block.attention = GroupedAttention(cfg, groups=1)
    block.attention.apply(init_weights)
attention = model.blocks[0].attention
names = ("key", "value", "query")
shapes = {name: tuple(getattr(attention, name).weight.shape) for name in names}
print(", ".join(f"{name} {shape}" for name, shape in shapes.items()))
after = sum(p.numel() for p in model.parameters())
print(f"parameters {before:,} -> {after:,}")
checks.assert_causal(model, cfg.vocab_size, length=16)
print("assert_causal: passed")
