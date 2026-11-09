import sys
from pathlib import Path

from lab.chat import load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from ask import born  # noqa: E402
from harness import model  # noqa: E402
from know import abstain, confident  # noqa: E402
from world import people, strangers  # noqa: E402

tok, net, world, names = load_tokenizer(), model("world"), people(), strangers()
said, conf = confident(net, tok, [born(p.name) for p in world] + [born(n) for n in names])
right = [s == p.town for s, p in zip(said, world, strict=False)] + [False] * len(names)

print("answer only when the confidence reaches the threshold")
print("threshold  answered  error  strangers answered  right answers lost")
for t in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
    cover, error = abstain(conf, right, t)
    fooled = sum(c >= t for c in conf[len(world):])
    lost = sum(r and c < t for c, r in zip(conf, right, strict=True))
    print(f"{t:9.2f} {cover:9.3f} {error:6.3f} {fooled:19d} {lost:19d}")
best = min(t / 100 for t in range(101) if abstain(conf, right, t / 100)[1] <= 0.05)
print(f"lowest threshold with an error of 0.05 at most: {best:.2f}, "
      f"answering {abstain(conf, right, best)[0]:.3f}")
