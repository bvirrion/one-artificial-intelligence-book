import torch
from lab.gpt import GPT, GPTConfig
from lab.modern import ModernConfig, ModernGPT
from lab.run import param_groups, residual_scale_


def describe(model):
    """The lab's groups for a model: AdamW accepts them, every tensor is placed once, and what decays."""
    decay, keep = param_groups(model, 0.1)
    torch.optim.AdamW([decay, keep], lr=2e-3)  # raises if a tensor is in two groups
    total = sum(p.numel() for p in model.parameters())  # parameters() yields a shared tensor once
    placed = len(decay["params"]) + len(keep["params"])
    assert placed == len(list(model.parameters()))
    n = sum(p.numel() for p in decay["params"])
    table = "decays" if any(p is model.token.weight for p in decay["params"]) else "does not decay"
    return f"{placed} tensors placed once; {n:,} of {total:,} decay ({n / total:.1%}); the token table {table}"


shape = {"vocab_size": 528, "d": 64, "heads": 4, "layers": 2, "block_size": 64}
for name, cfg in (("G3", GPTConfig(**shape)), ("G3, tied", ModernConfig(**shape, tie=True)),
                  ("RMSNorm, SwiGLU, tied", ModernConfig(**shape, norm="rms", ff="swiglu", tie=True))):
    torch.manual_seed(1)
    model = ModernGPT(cfg) if isinstance(cfg, ModernConfig) else GPT(cfg)
    print(f"{name:<22} {describe(model)}")

torch.manual_seed(1)
deep = GPT(GPTConfig(528, d=64, heads=4, layers=24, block_size=32))
residual_scale_(deep)
with torch.no_grad():
    x = deep.token(torch.randint(528, (8, 32))) + deep.position(torch.arange(32))
    for block in deep.blocks:
        x = block(x)
print(f"24 blocks after residual_scale_: the stream's std after the last block {x.std().item():.3f}")
