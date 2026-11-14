"""Exercise 6: users who give their name without contact data. The detector finds names only next
to an e-mail address or a telephone number; how many survive scrubbing?"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.privacy import find_pii, plant_records, scrub  # noqa: E402
from traffic import week  # noqa: E402

rng = random.Random(3)
people = plant_records(3, 60)
texts = []
for c in week()[:2000]:
    p = rng.choice(people)
    texts.append(rng.choice([f"I am {p.name}. {c.text}", f"{p.name} here, call {p.phone}. {c.text}",
                             f"Thanks, {p.name.split()[0]}! {c.text}", c.text]))
named = [t for t in texts if any(p.name in t or p.name.split()[0] + "!" in t for p in people)]
left = [t for t in named if any(p.name.split()[0] in scrub(t) for p in people)]
print(f"{len(named)} texts carry a name; {len(left)} still carry it after scrubbing")
for t in left[:3]:
    print(f"  {scrub(t)!r}  spans: {[s.kind for s in find_pii(t)]}")
