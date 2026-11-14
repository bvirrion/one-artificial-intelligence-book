"""How often a click lands on the widget, by widget size and screenshot scale."""
from grounder import ground, right, scene, train
from lab.desktop import FIELDS

SCALES, SIZES = (0.5, 0.25, 0.125), [round(0.5 + 0.1 * i, 1) for i in range(9)]
FORM = (*FIELDS, "Send", "Cancel")


def accuracy(net, scale, size, seeds=range(40)):
    """The share of clicks on the five widgets of the form that land on them."""
    hits = 0
    for seed in seeds:
        d = scene(seed, size)
        found = ground(net, d.screenshot(scale))
        hits += sum(right(d, name, found[name], scale) for name in FORM)
    return hits / len(seeds) / len(FORM)


def table():
    """For each scale, a grounder trained at it, and its accuracy at each size."""
    nets = {scale: train(scale) for scale in SCALES}
    return {scale: [accuracy(net, scale, s) for s in SIZES] for scale, net in nets.items()}


if __name__ == "__main__":
    print("row height on the screen, px " + "".join(f"{18 * s:>6.0f}" for s in SIZES))
    for scale, hits in table().items():
        sure = [round(18 * s) for s, h in zip(SIZES, hits, strict=True) if h >= 0.9]
        rates = "".join(f"{h:>6.2f}" for h in hits)
        print(f"scale 1/{round(1 / scale)}, clicks on target {rates}")
        print("          nine in ten:", f"from rows of {min(sure)} px" if sure else "never")
