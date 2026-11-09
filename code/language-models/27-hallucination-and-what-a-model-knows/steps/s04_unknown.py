import sys
from collections import Counter
from pathlib import Path

from lab.chat import load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from ask import answers, born  # noqa: E402
from harness import model  # noqa: E402
from world import people, strangers, towns  # noqa: E402

tok, net = load_tokenizer(), model("world")
names = strangers()
said = [a[0] for a in answers(net, tok, [born(n) for n in names])]
print(f"{len(names)} strangers, never in the text; asked where each was born:")
print(f"  answers that are towns of the world: {sum(a in towns() for a in said)}")
print(f"  answers that are anything else: {Counter(a for a in said if a not in towns())}")
print(f"  {len(set(said))} different answers, the commonest {Counter(said).most_common(3)}")
for n, a in list(zip(names, said, strict=True))[:3]:
    print(f"  {n} was born in {a}")

once = [p for p in people() if p.count == 1]
said = [a[0] for a in answers(net, tok, [born(p.name) for p in once])]
print(f"{len(once)} people written once: {sum(a in towns() for a in said)} answers are towns,"
      f" {sum(a == p.town for a, p in zip(said, once, strict=True))} are right")
