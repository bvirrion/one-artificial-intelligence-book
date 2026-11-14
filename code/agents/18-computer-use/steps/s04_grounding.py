"""Visual grounding: a small network finds each widget in a half-size screenshot."""
from grounder import ground, right, scene, train
from lab.desktop import TARGETS, Desktop

SCALE = 0.5
net = train(SCALE)
print(f"{sum(p.numel() for p in net.parameters()):,} weights, trained on 1,024 screens")

hits, there = dict.fromkeys(TARGETS, 0), dict.fromkeys(TARGETS, 0)
for seed in range(300):
    d = scene(seed)
    found = ground(net, d.screenshot(SCALE))
    for name in TARGETS:
        hits[name] += right(d, name, found[name], SCALE)
        there[name] += name in d.widgets()
for name in TARGETS:
    print(f"{name:<8} right {hits[name] / 300:.3f}, on the screen in {there[name]} of 300")
print(f"all      right {sum(hits.values()) / 300 / len(TARGETS):.3f}")

d = Desktop(seed=1)
shot, send = d.screenshot(SCALE), next(n for n in d.tree() if n["name"] == "Send")
x, y = ground(net, shot)["Send"]
print(f"Send in the {shot.width} x {shot.height} screenshot: ({x:.1f}, {y:.1f})")
print(f"on the screen: ({x / SCALE:.0f}, {y / SCALE:.0f}); Send's box: {send['box']}")
