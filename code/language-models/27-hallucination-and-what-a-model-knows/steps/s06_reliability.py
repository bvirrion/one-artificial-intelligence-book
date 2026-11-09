import sys
from pathlib import Path

from lab.chat import load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from ask import born  # noqa: E402
from harness import model  # noqa: E402
from know import confident, reliability  # noqa: E402
from world import people, strangers  # noqa: E402

tok, net, world, names = load_tokenizer(), model("world"), people(), strangers()
said, conf = confident(net, tok, [born(p.name) for p in world] + [born(n) for n in names])
right = [s == p.town for s, p in zip(said, world, strict=False)] + [False] * len(names)

for label, part in (("everyone", slice(None)), ("the known", slice(len(world))),
                    ("strangers", slice(len(world), None))):
    rows, ece = reliability(conf[part], right[part])
    print(f"{label}: {len(conf[part])} questions, accuracy "
          f"{sum(right[part]) / len(right[part]):.3f}, ECE over 10 bins {ece:.3f}")
print("\nbin   questions  confidence  accuracy  gap")
rows, _ = reliability(conf, right)
for low, n, mean, acc in rows:
    print(f"{low:.1f} {n:10d} {mean:11.3f} {acc:9.3f} {acc - mean:+6.3f}")
