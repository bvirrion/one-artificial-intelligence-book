from lab.base_model import BASE
from lab.gpt import GPT
from lab.modern import ModernConfig, ModernGPT, MoEFeedForward


def params(module):
    return sum(p.numel() for p in module.parameters())


d, h, n = BASE.d, BASE.heads, BASE.layers
print(f"BASE: {params(GPT(BASE)):,} parameters, {2 * n * d * 4:,} bytes of float32 cache per token")
for groups in (2, 1):
    model = ModernGPT(ModernConfig(*vars(BASE).values(), groups=groups))
    print(f"shared keys, {groups} key-value head(s) for {h} query heads: {params(model):,} parameters, "
          f"{2 * n * (d // h) * groups * 4:,} bytes of cache per token")
moe, dense = MoEFeedForward(BASE), GPT(BASE).blocks[0].feed_forward
print(f"experts, 16 of which 2 per token: {params(moe):,} feed-forward parameters per block against "
      f"{params(dense):,}, for the same multiply-adds per token, plus the router's")
k = 3
print(f"depthwise separable {k}x{k} convolution over {d} channels: {k * k * d + d * d:,} weights against "
      f"{k * k * d * d:,}, {k * k * d * d / (k * k * d + d * d):.1f} times fewer")
