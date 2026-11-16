"""Where the single frame's accuracy comes from: the same model on held-out clips whose
background agrees with the direction in 90 %, 50 % and 10 % of the clips."""
from actions import accuracy, make_actions, trained

model = trained("frame")
for shortcut in (0.9, 0.5, 0.1):
    x, y, dark = make_actions(500, seed=3, shortcut=shortcut)
    agree = ((y == 0) == dark).mean()
    print(f"background agrees in {shortcut:.0%} of the clips (drawn {agree:.3f}):"
          f" accuracy {accuracy(model, x, y):.3f}")
