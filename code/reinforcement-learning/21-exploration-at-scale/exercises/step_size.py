"""Exercise 8: why so few late episodes pay at N = 20. The count agent's Q is the mean of all its targets; give it a
step of at least 0.1 or 0.5 instead, so that a new target weighs at least that much, and compare."""
from _load import load

N = 20
for step in (None, 0.1, 0.5):
    edit = "/ n[s, row, col, a]\n" if step is None else f"* np.maximum(1 / n[s, row, col, a], {step})\n"
    ns = load("s04_scale.py", [("/ n[s, row, col, a]\n", edit)])
    label = "mean of targets" if step is None else f"step at least {step}"
    for beta in (0.01, 0.1):
        paid = ns["rewarded"](N, *ns["count_agent"](N, beta=beta), 3000)
        print(f"{label:18s}, beta {beta}: {paid.any(0).sum():3d} of 100 seeds paid; first paid episode, median "
              f"{sorted(paid.argmax(0))[50] + 1}; episodes 2,801-3,000 paid {paid[-200:].mean():5.1%}")
