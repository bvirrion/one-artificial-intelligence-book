import sys
import textwrap
from pathlib import Path

from lab.chat import load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from ask import born  # noqa: E402
from claims import write  # noqa: E402
from harness import model, record  # noqa: E402
from world import people  # noqa: E402

run = record("world")
seen = 5000 * 16 * 64
print(f"trained in {run['seconds']:.0f} laptop seconds: {run['train_tokens']:,} tokens of "
      f"text, {seen:,} seen, {seen / run['train_tokens']:.1f} passes")
print(f"last training loss {run['curve']['train'][-1]:.3f}, "
      f"on the same world rewritten {run['val']:.3f}")

tok, net = load_tokenizer(), model("world")
for p in (people()[-1], people()[0]):
    print(f"\nwritten {p.count} time{'s' * (p.count > 1)}: born in {p.town} in {p.year}, a {p.job}, "
          f"lives in {p.home}")
    print(textwrap.fill(write(net, tok, [born(p.name)])[0], 88))
