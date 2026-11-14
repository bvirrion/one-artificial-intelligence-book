"""Pixels or text: what one observation costs, in tokens."""
import json
from math import ceil

from lab.agent import count_tokens
from lab.desktop import Desktop, H, W


def image_tokens(width, height):
    """One visual token for each 28 x 28 patch of the image, the rule of one public API."""
    return ceil(width / 28) * ceil(height / 28)


def line(node):
    """A node of the tree as one short line of text."""
    value = f" = {node['value']!r}" if "value" in node else ""
    focused = " (focused)" if node.get("focused") else ""
    return f"[{node['id']}] {node['role']} {node['name']}{value}{focused}"


if __name__ == "__main__":
    for scale in (1, 0.5, 0.25, 0.125):
        w, h = round(W * scale), round(H * scale)
        tokens = image_tokens(w, h)
        print(f"this screen at 1/{round(1 / scale)}: {w:>4} x {h:<4} {tokens:>5} tokens")
    for w, h in ((1280, 800), (1920, 1080), (2560, 1600)):
        print(f"a screen of     {w:>4} x {h:<4} {image_tokens(w, h):>5} tokens")

    d = Desktop(seed=1)
    d.act({"action": "click", "id": 3})
    d.act({"action": "type", "text": "Ana Ruiz"})
    full, short = json.dumps(d.tree()), "\n".join(line(node) for node in d.tree())
    print(f"the tree as JSON: {len(full):>4} characters, {count_tokens(full):>4} tokens")
    print(f"the tree as text: {len(short):>4} characters, {count_tokens(short):>4} tokens")
    print(short)
