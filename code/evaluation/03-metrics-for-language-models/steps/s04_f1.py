from collections import Counter


def token_f1(reply: str, target: str) -> tuple[float, float, float]:
    """Precision, recall and F1 of the reply's words against the target's, with repeats."""
    r, t = reply.split(), target.split()
    common = sum((Counter(r) & Counter(t)).values())
    if common == 0:
        return 0.0, 0.0, 0.0
    p, q = common / len(r), common / len(t)
    return p, q, 2 * p * q / (p + q)


for target, reply in [
    ("seven span felt", "sevel felt"),
    ("report yield flips", "report yield"),
    ("layer lakes lava", "layer lakes lakes lakes"),
    ("hold pivot prior", "prior pivot hold"),
]:
    p, q, f = token_f1(reply, target)
    print(f"{reply!r:<26} vs {target!r:<20} precision {p:.2f}  recall {q:.2f}  F1 {f:.2f}")
