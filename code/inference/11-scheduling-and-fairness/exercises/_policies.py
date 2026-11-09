"""The chapter's policies and trace builder, read from step s04's file (and Strict from s08's), for the exercises."""
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load():
    src = (STEPS / "s04_vtc.py").read_text(encoding="utf8")
    ns: dict = {}
    exec(src[:src.index("for rate_b in")], ns)  # imports, COST, weights, two_tenants, RoundRobin, VTC, table
    s08 = (STEPS / "s08_priority.py").read_text(encoding="utf8")
    exec(s08[s08.index("class Strict"):s08.index("\n\nprint(")], ns)
    return ns
