"""The chapter's campaign, model, detectors and acceptance test: the definitions of
steps/s08_set.py, without its runs."""
from pathlib import Path

_SRC = (Path(__file__).resolve().parents[1] / "steps" / "s08_set.py").read_text(encoding="utf8")
exec(compile(_SRC[:_SRC.index("runs = {f: replay")], "s08_set.py", "exec"), globals())


def pages(fire):  # noqa: F811 (the step defines it later, after its runs)
    """A page is a firing day after a quiet one (chapter 8)."""
    return fire & ~fire.shift(1, fill_value=False)


def first(fire, start):
    """Days from `start` to the first firing day, or None."""
    after = fire.loc[start:]
    return int(after.idxmax() - start) if after.any() else None
