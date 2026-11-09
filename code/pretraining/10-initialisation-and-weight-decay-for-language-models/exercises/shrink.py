"""Exercise 8: how much AdamW's decay alone shrinks a weight over G3's recipe: the product of (1 - lr_t * lambda)
over the steps, for several strengths."""
import math

from lab.base_model import TrainRecipe, recipe_lr

recipe = TrainRecipe(steps=2000, batch_size=16, lr=2e-3, warmup=100)
lrs = [recipe_lr(recipe, step) for step in range(recipe.steps)]
print(f"sum of the learning rates over the run: {sum(lrs):.4f}")
print(f"{'lambda':>7}{'product':>10}{'exp(-lambda sum)':>18}")
for decay in (0.01, 0.1, 1.0):
    product = math.prod(1 - lr * decay for lr in lrs)
    print(f"{decay:7.2f}{product:10.4f}{math.exp(-decay * sum(lrs)):18.4f}")
