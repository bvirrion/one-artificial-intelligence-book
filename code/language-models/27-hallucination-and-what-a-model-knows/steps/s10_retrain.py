import sys
from pathlib import Path

from lab.chat import load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from ask import answers  # noqa: E402
from harness import model, record  # noqa: E402
from know import prompt, recall  # noqa: E402
from world import people  # noqa: E402

tok, world = load_tokenizer(), people()
movers = [p for p in world if p.moved_to]
stayers = [p for p in world if not p.moved_to]
runs = {"none": ("world", {}), "late, 600 steps": ("update", {"mix": "late"}),
        "replay, 600 steps": ("update", {"mix": "replay"}),
        "replay, 1200 steps": ("update", {"mix": "replay", "steps": 1200})}

print("further training   new home  old home  stayers' town  stayers' home  early loss")
for label, (kind, options) in runs.items():
    net = model(kind, **options)
    said = [a[0] for a in answers(net, tok, [prompt(p, "home") for p in movers])]
    new = sum(a == p.moved_to for a, p in zip(said, movers, strict=True)) / len(movers)
    old = sum(a == p.home for a, p in zip(said, movers, strict=True)) / len(movers)
    town, home = (sum(recall(net, tok, stayers, f).values()) / 6 for f in ("town", "home"))
    print(f"{label:18s} {new:9.3f} {old:9.3f} {town:14.3f} {home:14.3f} "
          f"{record(kind, **options)['val']:11.3f}")
