"""Exercise 5: what the hooks log when they are left on during an evaluation that follows the update."""
from _g2 import run

clean = run("hooks_clean", steps=600, every=100)
leaky = run("hooks_leaky", steps=600, every=100, hooks_in_eval=True)
print("update   block1 std, update's batch   block1 std, as logged with the hooks left on")
for u in (100, 300, 600):
    print(f"{u:6d}{clean['block1_std'][u - 1]:20.3f}{leaky['block1_std'][u - 1]:38.3f}")
print(f"same weights in both runs: {bool((clean['loss'] == leaky['loss']).all())}")
