def to_x0(out, x, a, s, target):
    """The clean data implied by a model output at x = a x0 + s eps."""
    if target == "eps":
        if a == 0:
            raise ValueError("no signal left: an eps model cannot give x0 here")
        return (x - s * out) / a
    if target == "v":  # v = a eps - s x0
        return a * x - s * out
    return out


def to_eps(out, x, a, s, target):
    """The noise implied by a model output at x = a x0 + s eps."""
    if target == "x0":
        if s == 0:
            raise ValueError("no noise to recover at k = 0")
        return (x - a * out) / s
    if target == "v":
        return s * x + a * out
    return out
