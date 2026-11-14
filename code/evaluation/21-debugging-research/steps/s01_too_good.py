from trial import run

old = {}  # chapter 17's recipe, as it was
new = {"augment": 1, "leak": 1}  # the new augmentation, as it was committed
for name, cfg in (("old", old), ("new", new)):
    ev, tr = run(cfg)
    print(f"{name}: evaluation {ev:.2f}%, training {tr:.2f}%")
gain = run(new)[0] - run(old)[0]
print(f"gain {gain:+.2f} points: {round(3 * gain)} more of the 300 evaluation images")
