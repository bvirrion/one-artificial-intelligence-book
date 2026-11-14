"""Exercise 8: messages that ask about two shipments at once. Version 2 tracks the first id
and answers; a version 4 hands off any message with more than one id."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import system  # noqa: E402
from system import reply  # noqa: E402

rng = random.Random(8)
asks = [(f"Where are SH-{a} and SH-{b}?", (f"SH-{a}", f"SH-{b}"))
        for a, b in ((rng.randrange(10000, 20000), rng.randrange(10000, 20000))
                     for _ in range(200))]
system.IDS[4] = r"^(?!.*\d{5}.*\d{5}).*?" + system.IDS[2]  # an id, only if there is one
for version in (2, 4):
    replies = [reply(text, version)[0] for text, _ in asks]
    half = sum(not r.startswith("[handoff]") for r in replies)
    both = sum(all(i in r for i in ids) for r, (_, ids) in zip(replies, asks, strict=True))
    print(f"version {version}: {half} of 200 answered about one shipment only, "
          f"{both} about both")
