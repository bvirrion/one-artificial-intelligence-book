"""A runbook as a function: an alert and the run's log in, the checks it made and one recommended action out, as a
record that can be kept. Tried on three real runs, each with one fault."""
import json
import math
import statistics
import tempfile
from dataclasses import dataclass, field

from lab.distckpt import complete_steps
from watched import read_log, run


@dataclass
class Record:
    alert: str
    checks: list = field(default_factory=list)  # (question, answer), in the order asked
    action: str = "page a human: roll back or ride it out"


def runbook(alert, lines, saved):
    """`lines`: the run's log so far; `saved`: the steps of its complete checkpoints."""
    record = Record(alert)

    def ask(question, answer):
        record.checks.append((question, answer))
        return answer

    def back_to(step):  # the newest checkpoint saved before `step`
        return max((s for s in saved if s <= step), default=0)

    last = {line["rank"]: line["step"] for line in lines}
    if behind := ask("ranks behind the others", [r for r in sorted(last) if last[r] < max(last.values())]):
        record.action = f"cordon rank {behind[0]}; restart from step {max(saved, default=0)}"  # nothing is corrupt
    elif bad := ask("first value not finite (rank, step)", next(((x["rank"], x["step"]) for x in lines
                                                                 if not math.isfinite(x["loss"] + x["gnorm"])), None)):
        record.action = f"stop; cordon rank {bad[0]}; roll back to step {back_to(bad[1])}"
    elif odd := ask("first gradient norm 3x the other ranks' (rank, step)", outlier(lines)):
        record.action = f"stop; cordon rank {odd[0]}; roll back to step {back_to(odd[1])}"
    return record


def outlier(lines):
    by_step = {}
    for x in lines:
        by_step.setdefault(x["step"], {})[x["rank"]] = x["gnorm"]
    for step, norms in sorted(by_step.items()):
        if len(norms) < 3:  # too few ranks to call one of them odd
            continue
        for rank, norm in norms.items():
            if norm > 3 * statistics.median(v for r, v in norms.items() if r != rank):
                return rank, step
    return None


if __name__ == "__main__":
    for alert, fault in (("no progress", {"freeze": (2, 100)}), ("not finite", {"nan": (3, 130)}),
                         ("loss high", {"wrong": (3, 110)})):
        with tempfile.TemporaryDirectory() as folder:
            run(29952, folder, steps=140, timeout=5, **fault)
            record = runbook(alert, read_log(folder)[0], complete_steps(f"{folder}/ckpt"))
        print(f"alert: {record.alert}")
        for question, answer in record.checks:
            print(f"  {question}: {json.dumps(answer)}")
        print(f"  -> {record.action}")
