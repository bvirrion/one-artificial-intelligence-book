"""The screenshot is a quarter of the screen; the click uses its coordinates as they are."""
import textwrap

from grounder import ground, train
from screen_tasks import TASK, episode, judge

SCALE = 0.25


def click_on(d, net, name, scale, found=None):
    """Click where the network sees the widget, in a new screenshot or in what it found."""
    found = found or ground(net, d.screenshot(scale))
    if found[name] is None:
        return f"{name} not seen"
    x, y = found[name]
    return d.act({"action": "click", "x": x, "y": y})


def pixel_agent(d, net, task, scale):
    said = []
    for name, text in task.items():
        said += [click_on(d, net, name, scale), d.act({"action": "type", "text": text})]
    return said + [click_on(d, net, "Send", scale)]


if __name__ == "__main__":
    net, d = train(SCALE), episode(1)
    send = next(node["box"] for node in d.tree() if node["name"] == "Send")
    x, y = ground(net, d.screenshot(SCALE))["Send"]
    print(f"Send seen at ({x:.0f}, {y:.0f}) in the 100 x 64 shot; on the screen it is {send}")
    print(textwrap.fill(" | ".join(pixel_agent(d, net, TASK, SCALE)), 90))
    runs = [episode(seed) for seed in range(100)]
    right = sum(pixel_agent(d, net, TASK, SCALE) and judge(d)[0] for d in runs)
    print(right, "of 100 sent right")
