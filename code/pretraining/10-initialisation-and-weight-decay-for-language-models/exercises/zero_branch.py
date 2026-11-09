"""Exercise 4: Fixup's first rule on the lab's GPT, which keeps its norms. The last linear map of every residual
branch starts at zero, against the default start and the 1/sqrt(2N) scale: 8 blocks, 300 steps, two seeds."""
from _step import run

ns = run("s06_short.py", stop="print(f\"8 blocks, 300 steps")
train = ns["train"]
torch = ns["torch"]


def zero_branches(model):
    with torch.no_grad():
        for block in model.blocks:
            block.attention.out.weight.zero_()
            block.feed_forward[2].weight.zero_()


ns["residual_scale_"] = zero_branches  # train(..., scale=True) now zeroes the branches instead
print(f"{'seed':>4}{'zeroed: step 50':>17}{'held-out':>10}")
for seed in (1, 2):
    _, losses, held_out = train(8, seed=seed, scale=True)
    print(f"{seed:4d}{losses[49]:17.3f}{held_out:10.3f}")
