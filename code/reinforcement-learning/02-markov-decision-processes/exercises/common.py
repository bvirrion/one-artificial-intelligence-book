"""The chapter's functions, without the runs that follow them in the step files."""
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"


def functions(step="s11_two_prizes.py", stop='\nprint("gamma     near'):
    """Exec a step's source up to the line where its printing starts."""
    names = {}
    exec((STEPS / step).read_text(encoding="utf8").split(stop)[0], names)
    return names
