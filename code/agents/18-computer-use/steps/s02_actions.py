"""Actions, and what each one changes in the tree."""
from lab.desktop import NAMES, Desktop, centre

d = Desktop(seed=1, send_ms=600)
boxes = {node["name"]: node["box"] for node in d.tree()}


def show(action):
    before = {node["id"]: node for node in d.tree()}
    said = d.act(action)
    changes, moved = [], 0
    for node in d.tree():
        old = before.get(node["id"], {})
        changes += [f"{NAMES[node['id'] - 1]}.{k}={v!r}" for k, v in node.items()
                    if k not in ("id", "box") and old.get(k) != v]
        moved += bool(old) and node["box"] != old["box"]
    changes += [f"{moved} boxes moved"] if moved else []
    print(f"t={d.t:>4} {str(action):<46} -> {said}")
    print(f"{'':7}{', '.join(changes) or 'no change'}")


show({"action": "type", "text": "Ana"})
show({"action": "click", "x": centre(boxes["To"])[0], "y": centre(boxes["To"])[1]})
show({"action": "type", "text": "Ana Ruiz"})
show({"action": "key", "key": "Tab"})
show({"action": "scroll", "dy": 12})
show({"action": "click", "x": centre(boxes["Send"])[0], "y": centre(boxes["Send"])[1]})
show({"action": "click", "id": 6})
show({"action": "wait", "ms": 600})
