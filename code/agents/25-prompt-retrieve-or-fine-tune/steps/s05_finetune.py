import random

import numpy as np
from catalogue import CATALOGUE, reworded
from lab.reader import answer_many, encode, name, prompt, town
from lab.reader import load as load_reader
from tune import load

reader, _ = load_reader()
tuned, report = load()  # trained once: about six minutes on one core, then cached
print(f"TUNED: READER plus {report['steps']} steps, {report['tokens']:,} tokens trained,"
      f" loss {report['curve'][0]:.2f} -> {report['curve'][-1]:.2f}")
for label, ask in (("as asked", lambda f: f.question()), ("reworded", reworded)):
    replies = answer_many(tuned, [(ask(f), []) for f in CATALOGUE])
    right = np.mean([r.text == f.value for r, f in zip(replies, CATALOGUE, strict=True)])
    cited = np.mean([r.cited is not None for r in replies])
    tokens = np.mean([len(encode(prompt(ask(f), []))) for f in CATALOGUE])
    print(f"TUNED, no passage, {label}: {right:.3f} right, {cited:.3f} cite,"
          f" {tokens:4.1f} tokens a question")
rng = random.Random(11)  # does it still read? 200 towns made up now, four passages each
fresh = [town(rng, name(rng, 3)) for _ in range(200)]
asked = [rng.choice(facts) for facts in fresh]
items = [(f.question(), [g.passage() for g in facts])
         for f, facts in zip(asked, fresh, strict=True)]
for label, model in (("READER", reader), ("TUNED", tuned)):
    replies = answer_many(model, items)
    right = np.mean([r.text == f.value for r, f in zip(replies, asked, strict=True)])
    print(f"{label:6} reading four passages of a new town: {right:.3f} right")
