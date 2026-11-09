from lab.gpt import GPTConfig
from lab.modern import GroupedAttention

cfg = GPTConfig(528, 64, 8, 2, 64)
print("groups  queries per group  parameters per block  cache bytes per token per block")
for groups in (1, 2, 4, 8):
    attention = GroupedAttention(cfg, groups)
    count = sum(p.numel() for p in attention.parameters())
    cache = 2 * groups * cfg.head_d * 4  # float32
    print(f"{groups:6d} {cfg.heads // groups:18d} {count:21,} {cache:32,}")
