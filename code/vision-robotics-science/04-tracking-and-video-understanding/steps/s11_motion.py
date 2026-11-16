"""Two inputs that carry motion: the middle frame with its difference to the next one, and a
spatio-temporal CNN over all 8 frames, trained on the same clips (once each, then cached)."""
from actions import accuracy, make_actions, trained

tests = {f"{s:.0%}": make_actions(500, seed=3, shortcut=s) for s in (0.9, 0.5, 0.1)}
for net in ("frame", "diff", "3d"):
    model = trained(net)
    scores = ", ".join(f"{name} {accuracy(model, x, y):.3f}"
                       for name, (x, y, _) in tests.items())
    print(f"{net:>5}: accuracy with the background agreeing in {scores}")
