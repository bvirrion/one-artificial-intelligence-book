"""The smallest divergence: two states, one parameter, and all of the triad."""


def run(update, w=1.0, alpha=0.1, steps=100):
    """Apply one update rule repeatedly, and print w at a few checkpoints."""
    row = []
    for t in range(1, steps + 1):
        w = update(w, alpha)
        if t in (1, 10, 50, 100):
            row.append(w)
    return row


GAMMA = 0.99


def triad(w, alpha):
    """V(s1) = w and V(s2) = 2w. Only s1 to s2 is ever updated, reward 0, bootstrapped."""
    return w + alpha * (0.0 + GAMMA * 2 * w - w) * 1


def no_bootstrap(w, alpha):
    """The true return is 0, so use that as the target."""
    return w + alpha * (0.0 - w) * 1


def on_policy(w, alpha):
    """s2 is visited as often as s1, and it ends the episode with reward 0."""
    w = w + alpha * (0.0 + GAMMA * 2 * w - w) * 1
    return w + alpha * (0.0 - 2 * w) * 2


def table(state, alpha):
    """No shared parameter: each state has its own entry."""
    v1, v2 = state
    return v1 + alpha * (0.0 + GAMMA * v2 - v1), v2


print("after updates:           1         10         50        100")
for name, rule in (("all three", triad), ("no bootstrap", no_bootstrap), ("on-policy", on_policy)):
    print(f"{name:14s}" + "".join(f"{w:11.3f}" for w in run(rule)))
print(f"{'a table':14s}" + "".join(f"{v[0]:11.3f}" for v in run(table, (1.0, 0.0))))
