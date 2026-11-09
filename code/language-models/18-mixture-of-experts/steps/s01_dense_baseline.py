from lab.gpt import GPT, GPTConfig
from lab.modern import MoEFeedForward

cfg = GPTConfig(528, 64, 4, 2, 64)
d = cfg.d


def count(module):
    return sum(p.numel() for p in module.parameters())


model = GPT(cfg)
dense = model.blocks[0].feed_forward
print(f"lab GPT {count(model):,} parameters, of which feed-forward "
      f"{2 * count(dense):,} in two blocks")
print(f"{'feed-forward of one block':26s} {'parameters':>10s}  multiply-adds per token")
wide = GPT(GPTConfig(528, 64, 4, 2, 64, ff_mult=32)).blocks[0].feed_forward
print(f"{'dense, hidden 4d = 256':26s} {count(dense):10,}  {2 * d * 256:10,}")
print(f"{'dense, hidden 32d = 2048':26s} {count(wide):10,}  {2 * d * 2048:10,}")
for experts, k, hidden in ((16, 16, 128), (16, 2, 128), (16, 1, 256)):
    moe = MoEFeedForward(cfg, experts, k, hidden=hidden)
    work = k * 2 * d * hidden + d * experts  # k experts, plus the router's scores
    used = (k * count(moe.experts[0]) + count(moe.router)) / count(moe)
    label = f"{experts} experts of {hidden}, top-{k}"
    print(f"{label:26s} {count(moe):10,}  {work:10,}   uses {used:.1%} of them")
