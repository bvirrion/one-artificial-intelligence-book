"""The criteria agreed in discovery, written as an eval in Book 11's harness: each reply
graded right or not, handled or handed off; each criterion judged on a Wilson interval."""
from lab.evalstats import mean_ci
from lab.harness import RAW, Grade, Item, Scripted, Suite, program, run
from system import reply

AGREED = {"wrong answers": ("wrong", "all", "at most", 0.01),  # measure, messages, sense, bar
          "handled": ("handled", "all", "at least", 0.60),  # the clerks take the rest
          "status right": ("right", "status", "at least", 0.90),
          "help right": ("right", "faq", "at least", 0.50)}


def grade(item, text):
    handled = not text.startswith("[handoff]")
    right = not handled if item.target is None else text.startswith(item.target + ":")
    detail = "handoff" if not handled else "right" if right else "wrong"
    return Grade(float(right), right, detail)


def suite(messages, name="help-desk"):
    """(text, kind, target) messages as an eval suite, graded by grade()."""
    items = [Item(f"{name}-{i:05d}", text, target, {"kind": kind})
             for i, (text, kind, target) in enumerate(messages)]
    return Suite(name, items, program(grade), format=RAW)


def evaluate(messages, version):
    """The system's replies to the messages, graded, through the harness."""
    def answer(request):
        return reply(request, version)[0]
    model = Scripted(answer, f"system-v{version}")  # not cached: replies are fast
    return run(suite(messages), model, cache=False)


def judge(results, criteria=AGREED):
    """(criterion, sense, bar, n, interval, met | missed | open | no data) for each."""
    rows = []
    for name, (measure, kind, sense, bar) in criteria.items():
        x = [{"wrong": r["detail"] == "wrong", "handled": r["detail"] != "handoff",
              "right": r["passed"]}[measure] for r in results.records
             if kind in ("all", r["meta"]["kind"])]
        if not x:
            rows.append((name, sense, bar, 0, None, "no data"))
            continue
        iv = mean_ci(x, method="wilson")
        low, high = (iv.low, iv.high) if sense == "at least" else (-iv.high, -iv.low)
        side = bar if sense == "at least" else -bar
        rows.append((name, sense, bar, len(x), iv,
                     "met" if low >= side else "missed" if high < side else "open"))
    return rows
