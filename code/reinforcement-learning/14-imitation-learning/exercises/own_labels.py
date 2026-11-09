"""Exercise 4 and a failure: DAgger whose new states are labelled by the learner itself instead of the expert."""
import numpy as np
from _load import load

OWN = [("new_states, new_actions = record(learner, roads)",
        "new_states = record(learner, roads)[0]\n        new_actions = learner.predict(new_states)"),
       ("yield i + 1, len(states), learner", "yield i + 1, (states, actions), learner")]
ns = load("s08_dagger.py", OWN)
OFFSETS = (0.05, 0.1, 0.2, 0.4)


def report(name, learner, states, actions):
    fit = np.mean((learner.predict(states) - actions) ** 2)
    truth = np.mean((learner.predict(states) - np.array([ns["expert"](s) for s in states])) ** 2)
    turns = " ".join(f"{learner(np.array([y, 0.0, 0.0])):6.3f}" for y in OFFSETS)
    print(f"{name:11s} {len(states):5d} pairs; off on {ns['off_road'](learner):2d} of 20; "
          f"error on its labels {fit:.1e}, against the expert {truth:.1e}; turns {turns}")


states, actions = ns["record"](ns["expert"], range(40))
print(f"the turn on a straight road at offsets of {OFFSETS} m; the expert's is minus the offset")
report("cloning", ns["Clone"](states, actions), states, actions)
for i, (all_states, all_actions), learner in ns["dagger"](states, actions, iterations=3):
    report(f"iteration {i}", learner, all_states, all_actions)
