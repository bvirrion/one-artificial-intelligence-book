from lab.nas import BLOCK, CAP, DIMS, FF_MULTS, HEADS, LAYERS, count_params, flops_per_token, space

cfgs = space()
grid = len(DIMS) * len(HEADS) * len(LAYERS) * len(FF_MULTS)
print(f"{grid} shapes in the grid, {len(cfgs)} under {CAP:,} parameters, all with a block of {BLOCK} tokens")
sizes = sorted(count_params(cfg) for cfg in cfgs)
print(f"parameters from {sizes[0]:,} to {sizes[-1]:,}")
print("  d  layers  ff  parameters  kFLOP per token    (2 heads; 4 heads have the same counts)")
for cfg in cfgs:
    if cfg.heads == 2:
        kflop = flops_per_token(cfg, 32) / 1e3
        print(f"{cfg.d:3}  {cfg.layers:6}  {cfg.ff_mult:2}  {count_params(cfg):10,}  {kflop:15,.0f}")
