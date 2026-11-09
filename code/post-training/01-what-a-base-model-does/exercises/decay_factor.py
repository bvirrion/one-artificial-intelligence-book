"""Exercise 1: how much AdamW's weight decay shrinks a row that never receives a gradient."""
import math

from lab.base_model import TIERS, recipe_lr

for tier in ("small", "base"):
    cfg, recipe = TIERS[tier]
    factor = math.prod(1 - recipe_lr(recipe, s) * recipe.weight_decay for s in range(recipe.steps))
    fresh = 0.02 * cfg.d ** 0.5
    print(f"{tier}: shrink factor {factor:.4f}, fresh row {fresh:.3f}, after training {fresh * factor:.3f}")
