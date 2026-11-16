"""The chapter's shop, logged pages, test set, nDCG, swap experiment and IPW: the
definitions of steps/s09_ipw.py, without its run."""
from pathlib import Path

_SRC = (Path(__file__).resolve().parents[1] / "steps" / "s09_ipw.py").read_text(encoding="utf8")
exec(compile(_SRC[:_SRC.index("naive = ")], "s09_ipw.py", "exec"), globals())
