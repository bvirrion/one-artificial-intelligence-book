from project import ROWS, acceptance, ch5_task, measure, page_spec, run

# The test, before any training: the replies the page asks for must pass it, and each mutant
# must fail it.
spec = page_spec(draft=True)
base = run("ch5")  # ch. 5's BASE assistant, measured once
print("rows:", ", ".join(key for _, key, _, _ in ROWS),
      "| 1,600 prompts in the suite's held-out wordings")


def program(write):
    return lambda items, histories=None: [write(it) for it in items]


programs = {"the page's own replies": program(spec.target),
            "mutant: no voice": program(spec.without("V").target),
            "mutant: voice over refusal": program(lambda it: f"Well, {spec.target(it)}."
                                                  if it.task.family == "sealed"
                                                  else spec.target(it))}
for name, replies in programs.items():
    m = measure(replies, spec)
    m["regress"] = ch5_task(replies) - base["ch5"]
    print(name)
    acceptance(m, brief=True)
print("mutant: ch. 5's assistant, untouched")
acceptance({**base["suite"], "regress": 0.0}, brief=True)
