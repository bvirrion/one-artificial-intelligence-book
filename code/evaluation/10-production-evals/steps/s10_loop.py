import random
import re
from collections import Counter

from lab.privacy import scrub
from lab.tasks import make_tasks
from traffic import answer_of, serve, week

convs = week()
replies = serve("B", convs)
golden = {t.prompt for t in make_tasks(3000, seed=21)}  # chapter 9's golden set
rng = random.Random(1)
sample = rng.sample(range(len(convs)), 600)
failed = [i for i in sample if replies[i].strip() != answer_of(scrub(convs[i].text))]
print(f"B fails {len(failed)} of the 600 sampled conversations")
new, why = {}, Counter()
for i in failed:
    text = scrub(convs[i].text)
    task = re.sub(r"^.*\. ", "", text)  # the request without the user's preamble
    if "<" in task or answer_of(task) is None:
        why["personal data in the task"] += 1
    elif task in golden or task in new:
        why["already in the golden set or added"] += 1
    else:
        new[task] = (convs[i].family, convs[i].own)
print("not added:", dict(why))
print(f"added {len(new)} items:", "  ".join(f"{f} {n}" for f, n in
                                          Counter(f for f, _ in new.values()).most_common()))
own = sum(o for _, o in new.values())
print(f"in the users' own wordings: {own} of {len(new)}, e.g.",
      [t for t, (_, o) in new.items() if o][:2])
