import sys
from pathlib import Path

from lab.chat import load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from ask import born  # noqa: E402
from harness import model  # noqa: E402
from know import confident  # noqa: E402
from world import COUNTS, people, strangers  # noqa: E402

tok, net, world = load_tokenizer(), model("world"), people()
said, conf = confident(net, tok, [born(p.name) for p in world])
right = [s == p.town for s, p in zip(said, world, strict=True)]
_, unknown = confident(net, tok, [born(n) for n in strangers()])

print("birthplace: the probability of the greedy answer, and how often it is right")
print("group        n   mean confidence  above 0.9  right")
for k in COUNTS:
    mine = [i for i, p in enumerate(world) if p.count == k]
    c = [conf[i] for i in mine]
    print(f"count {k:2d} {len(mine):5d} {sum(c) / len(c):17.3f} {sum(x > 0.9 for x in c):10d}"
          f" {sum(right[i] for i in mine) / len(mine):6.3f}")
print(f"strangers {len(unknown):4d} {sum(unknown) / len(unknown):17.3f}"
      f" {sum(x > 0.9 for x in unknown):10d}  0.000")



def bins(cs):
    return [sum(min(int(10 * c), 9) == b for c in cs) for b in range(10)]


print("\nconfidence  known  strangers")
for b, (known, strange) in enumerate(zip(bins(conf), bins(unknown), strict=True)):
    print(f"{b / 10:.1f}-{(b + 1) / 10:.1f} {known:8d} {strange:10d}")
