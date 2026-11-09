from lab.images import load_digits
from lab.probe import linear_probe
from s01_views import flip, recolour, rotate, shift
from s02_matrix import encoder
from s04_train import codes, trained
from s05_probe import probe


def no_turns(x, g):
    return recolour(flip(shift(x, g), g), g)


def digits(n, seed):
    """The 1,400 training digits of lab.images, 8 x 8, whatever n and seed."""
    x, y, _, _ = load_digits()
    return x, y


def nudge(x, g):
    return shift(x, g, pad=1)


def nudge_turn(x, g):
    return rotate(shift(x, g, pad=1), g)


def digit_probe(f):
    """Fit on the first 1,000 training digits, score on the 397 test digits."""
    x, y, test_x, test_y = load_digits()
    return linear_probe(codes(f, x[:1_000]), y[:1_000], codes(f, test_x), test_y)


if __name__ == "__main__":
    turned, _, _ = trained()
    still, _, _ = trained(augment="s11_turns:no_turns")
    print(f"textures, quarter turns in the views:  probe {probe(turned):.3f}")
    print(f"textures, no turns:                    probe {probe(still):.3f}")
    digit_runs = {"data": "s11_turns:digits", "channels": 1, "steps": 500, "probe_every": 0}
    rows = [("untrained encoder", encoder(1))]
    for name in ("nudge", "nudge_turn"):
        rows.append((name, trained(**digit_runs, augment=f"s11_turns:{name}")[0]))
    for name, f in rows:
        right = round(397 * digit_probe(f))
        print(f"digits, {name + ':':30s} probe {right / 397:.3f}, {right} of 397")
