"""Per conversation: whether a version's reply is right, and what the simulated user did."""
from traffic import serve, user, week


def outcomes(version, convs=None, wrap=None):
    """(right, action) per conversation; wrap, if given, makes each reply what is shown."""
    convs = convs or week()
    rows = []
    for i, (c, r) in enumerate(zip(convs, serve(version, convs), strict=True)):
        shown = wrap(r) if wrap else r
        rows.append((r.strip() == c.answer, user(c, shown, i)))  # user i, any version
    return rows
