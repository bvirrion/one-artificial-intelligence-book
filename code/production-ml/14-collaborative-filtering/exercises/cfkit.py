"""The chapter's world, split and models: the definitions of steps/s07_als.py, without
its run."""
from pathlib import Path

import numpy as np

_SRC = (Path(__file__).resolve().parents[1] / "steps" / "s07_als.py").read_text(encoding="utf8")
exec(compile(_SRC[:_SRC.index("X, Y = als(R, verbose=True)")], "s07_als.py", "exec"), globals())
TOP100 = np.argsort(-popularity, kind="stable")[:100]  # noqa: F821 (defined by the exec)


def scores_of(X, Y):
    """The test users' scores of every item."""
    return X[users] @ Y.T  # noqa: F821


def judge(scores, k=20):
    """Recall at k on the held-out views, the simulator's true utility of the top k, and
    the share of the top k among the 100 most viewed items."""
    ranked = top_k(scores, users, R, k)  # noqa: F821
    return (recall_at_k(ranked, held, k).mean(), world.utility(users, ranked).mean(),  # noqa: F821
            np.isin(ranked, TOP100).mean())
