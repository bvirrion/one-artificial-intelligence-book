"""The simulator of s12, its definitions without its table, for the exercises and the problem."""
from pathlib import Path

STEP = Path(__file__).resolve().parents[1] / "steps" / "s12_sim_public.py"


def simulator() -> dict:
    src = STEP.read_text(encoding="utf8")
    ns: dict = {}
    exec(src[:src.index('\nprint("4 GPUs')], ns)
    return ns
