"""The chapter's sessions, baselines, judge and trained transformer: the definitions of
steps/s06_train.py, without its run."""
import sys
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
_SRC = (STEPS / "s06_train.py").read_text(encoding="utf8")
exec(compile(_SRC[:_SRC.index("print(")], "s06_train.py", "exec"), globals())
from seqrec import CONFIG, DATA  # noqa: E402, F401 (re-exported, after the path is set)
