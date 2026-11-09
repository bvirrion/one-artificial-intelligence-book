import sys
from collections import Counter
from pathlib import Path

from lab.chat import load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from ask import answers  # noqa: E402
from claims import write  # noqa: E402
from harness import model  # noqa: E402
from know import prompt  # noqa: E402
from world import people  # noqa: E402

tok, net = load_tokenizer(), model("world")
movers = [p for p in people() if p.moved_to]
said = [a[0] for a in answers(net, tok, [prompt(p, "home") for p in movers])]
print(f"{len(movers)} people moved in 1975; the text ends in 1970. Where does each live?")
print(f"  the home of 1970: {sum(a == p.home for a, p in zip(said, movers, strict=True))}")
print(f"  the home of today: "
      f"{sum(a == p.moved_to for a, p in zip(said, movers, strict=True))}")
asked = [f"\n\nIn 1975, {p.name} moved to" for p in movers]
went = [a[0] for a in answers(net, tok, asked)]
pairs = list(zip(went, movers, strict=True))
print(f"asked where each moved in 1975: {sum(a == p.moved_to for a, p in pairs)} right, "
      f"{sum(a == p.home for a, p in pairs)} give the old home")
print("  the commonest next words:", Counter(went).most_common(3))
print("  one in full:", write(net, tok, asked[:1], length=24)[0])
