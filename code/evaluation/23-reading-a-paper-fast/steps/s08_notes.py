from dataclasses import dataclass, field

from paper import APPENDIX, TABLE, TITLE
from paperchecks import counts, gain


@dataclass
class Note:
    title: str
    claim: str
    evidence: str
    checks: list = field(default_factory=list)
    verdict: str = ""


note = Note(TITLE, "soft targets improve three tasks, by up to 14.4 points",
            "Table 1: five seeds, mean and sd; one figure; one ablation sentence")
for task, (items, n, m1, s1, m2, s2) in TABLE.items():
    _, low, _ = gain(m1, s1, m2, s2, n)
    bad = ", ".join(f"{m:.2f}" for m in (m1, m2) if not counts(m, items, n))
    side = "outside" if low > 0 else "inside"
    note.checks.append(f"{task}: gain {side} the spread"
                       + (f"; {bad} impossible for {items} x {n}" if bad else ""))
note.checks.append(f"tuning budgets {APPENDIX['baseline'][1]} against {APPENDIX['ours'][1]}")
note.verdict = "one gain to test again (digits), with a tuned baseline; the rest unsupported"
for name, value in vars(note).items():
    print(f"{name:<9}" + ("\n         ".join(value) if isinstance(value, list) else value))
