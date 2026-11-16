import torch
from lab.scenes import grade, make_scenes

PARTS = ("colour", "shape", "size", "place", "count", "all")
TARGETS = {"colour": 0.9, "shape": 0.6, "size": 0.6, "place": 0.5, "count": 0.8, "all": 0.3}
HELD = {("red", "triangle"), ("blue", "disc"), ("green", "cross"), ("yellow", "square")}


def copies(samples, train, threshold=1e-4):
    """The share of samples within a mean squared pixel distance `threshold` of one of the
    first 5,000 training scenes; unseen real scenes come no closer than 3e-4."""
    d = torch.cdist(samples.flatten(1), train[:5000].flatten(1)) ** 2 / samples[0].numel()
    return float((d.amin(1) < threshold).float().mean())


def acceptance(samples, captions, train, terminal_snr):
    """Every line of the test, with the targets fixed before any model was trained."""
    rates = grade(samples, captions)
    lines = [(f"{p:6} {rates[p]:.3f} (target {TARGETS[p]})", rates[p] >= TARGETS[p])
             for p in PARTS]
    share = copies(samples, train)
    lines.append((f"copies {share:.3f} (target 0)", share == 0))
    lines.append((f"end SNR {terminal_snr:.1e} (target under 1e-3)", terminal_snr < 1e-3))
    return lines, all(ok for _, ok in lines)


def report(name, lines, passed):
    print(f"{name}: {'ACCEPT' if passed else 'REJECT'}")
    for text, ok in lines:
        print(f"  {'pass' if ok else 'FAIL'}  {text}")


if __name__ == "__main__":
    train = make_scenes(5000, seed=1, exclude=HELD)
    test = make_scenes(256, seed=2, exclude=HELD)
    blank = torch.full_like(test.images, 0.1)  # a model that draws only the background
    real = acceptance(test.images, test.captions, train.images, 0.0)
    report("real validation scenes", *real)
    report("background only", *acceptance(blank, test.captions, train.images, 0.0))
