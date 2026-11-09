from lab.accounting import flops, memory_bytes, parameters
from lab.base_model import TIERS

TRAIN_TOKENS = 3_710_719  # the base corpus's training split, chapter 6

for tier in ("small", "base"):
    cfg, recipe = TIERS[tier]
    count = parameters(cfg)
    tokens = recipe.steps * recipe.batch_size * cfg.block_size
    print(f"{tier}: d={cfg.d}, h={cfg.heads}, N={cfg.layers}, T={cfg.block_size}, n_v={cfg.vocab_size}")
    print(f"  {count['total']:,} parameters, {count['token'] + count['head']:,} of them in the token table and head")
    print(f"  {recipe.steps:,} steps of B={recipe.batch_size}: {tokens:,} tokens, {tokens / TRAIN_TOKENS:.2f} epochs")
    print(f"  forward FLOPs per step {flops(cfg, cfg.block_size, recipe.batch_size)['total']:,}; "
          f"memory per step at most {memory_bytes(cfg, recipe.batch_size, cfg.block_size)['total'] / 2**20:.0f} MiB")
