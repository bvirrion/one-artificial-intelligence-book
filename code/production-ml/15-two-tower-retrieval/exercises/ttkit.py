"""The chapter's world, split, towers and losses: the definitions of steps/s05_logq.py,
without its run."""
from pathlib import Path

import numpy as np

_SRC = (Path(__file__).resolve().parents[1] / "steps" / "s05_logq.py").read_text(encoding="utf8")
exec(compile(_SRC[:_SRC.index("models = {")], "s05_logq.py", "exec"), globals())


def judge(model, k=50):
    """Recall at k on the held-out views, the same in the most popular decile and in the
    other nine, the simulator's true utility of the top k, and the catalogue coverage."""
    top = top_k(scores(model), k)  # noqa: F821 (defined by the exec)
    hit = recall_at_k(top, held, k)  # noqa: F821
    return (hit.mean(), hit[decile[held] == 0].mean(), hit[decile[held] > 0].mean(),  # noqa: F821
            world.utility(users, top).mean(), len(np.unique(top)) / N)  # noqa: F821
