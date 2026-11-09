from lab.accounting import parameters
from lab.base_model import BASE, SMALL
from lab.gpt import GPT


def count(cfg):
    """Trainable values of the lab's GPT, by component, from its shapes."""
    d, ff, N = cfg.d, cfg.ff_mult * cfg.d, cfg.layers
    return {"token": cfg.vocab_size * d, "position": cfg.block_size * d, "attention": N * 4 * d * d,
            "feed_forward": N * (d * ff + ff + ff * d + d), "norms": (2 * N + 1) * 2 * d, "head": d * cfg.vocab_size}


for name, cfg in [("small", SMALL), ("base", BASE)]:
    model = GPT(cfg)
    numel = sum(p.numel() for p in model.parameters())
    print(f"{name}: by hand {sum(count(cfg).values()):,}  numel {numel:,}  lab.accounting {parameters(cfg)['total']:,}")
for component, n in count(BASE).items():
    print(f"  {component:13s} {n:9,}")
with_buffers = numel + sum(b.numel() for b in model.buffers())
state = model.state_dict()
print(f"parameters and buffers: {with_buffers:,}, {with_buffers - numel:,} more")
print(f"state_dict: {len(state)} tensors, {sum(t.numel() for t in state.values()):,} values")
