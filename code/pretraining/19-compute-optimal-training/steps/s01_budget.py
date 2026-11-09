from lab.accounting import parameters
from lab.gpt import GPTConfig
from lab.scaling import C1, SPLITS, at_budget, flops_per_token

print(f"the budget: {C1:.3e} FLOPs, what G3 spends on 1,048,576 tokens")
print(f"{'model':9s}{'parameters':>12s}{'FLOPs/token':>13s}" f"{'tokens':>11s}{'updates':>9s}{'FLOPs':>11s}")
for shape in SPLITS:
    point = at_budget(*shape, C1)  # the tokens this size can see for the same FLOPs, in whole updates
    P = parameters(GPTConfig(528, point.d, point.heads, point.blocks, 64))["total"]
    per_token = flops_per_token(point)
    print(f"{point.name:9s}{P:12,}{per_token:13,.0f}{point.tokens:11,}"
          f"{point.steps:9,}{per_token * point.tokens:11.3e}")
