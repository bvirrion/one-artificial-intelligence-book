"""The acceptance test of ch. 8, written before the harness. acceptance(kit) runs the checks
against a harness module and returns (check, passed, detail) for each; a check that raises
fails, and its detail names the error."""
import time

from lab import harness as h
from lab.assistant import assistant


def acceptance(kit, only=None):
    out = []

    def check(n, name, fn):
        if only and n not in only:
            return
        try:
            ok, detail = fn()
        except Exception as e:  # a check that cannot run has failed
            ok, detail = False, f"raised {type(e).__name__}"
        out.append((n, name, bool(ok), detail))

    def files():
        same = [kit.load(s).fingerprint() == kit.build(s).fingerprint() for s in kit.SUITES]
        return len(same) == 4 and all(same), f"{sum(same)} of 4 suites"

    def scores():
        res = kit.evaluate()
        ivs = [r.score()["all"] for r in res.values()]
        ok = len(res) == 12 and all(i.low <= i.estimate <= i.high for i in ivs)
        return ok, f"{len(res)} runs"

    def warm():
        kit.evaluate()
        kit.CALLS["requests"] = 0
        kit.evaluate()
        return kit.CALLS["requests"] == 0, f"{kit.CALLS['requests']} requests"

    def stale():
        suite = kit.load("tasks")
        with kit.cold():  # an empty cache, so that only the first model fills it
            old = kit.run(suite, h.LabModel(*assistant(), "B"))
            kit.CALLS["requests"] = 0
            new = kit.run(suite, h.LabModel(*assistant(turns=3), "B"))  # A's weights
        asked, moved = kit.CALLS["requests"], old.per_item() != new.per_item()
        return asked == 600 and moved, f"{asked} requests, replies moved: {moved}"

    def parser():
        suite, model = kit.load("tasks"), h.LabModel(*assistant(), "B")
        a, b = kit.run(suite, model), kit.run(suite.replace(grader=h.normalised()), model)
        try:
            kit.compare(a, b)
        except ValueError:
            return True, "refused"
        return False, "compared"

    def unpaired():
        suite = kit.load("tasks")
        a = kit.run(suite, h.LabModel(*assistant(), "B"))
        b = kit.run(suite, h.LabModel(*assistant(tier="small"), "small"))
        lost = h.Results(b.config, b.records[37:])  # a run that lost its first 37 records
        try:
            kit.compare(a, lost)
        except ValueError:
            return True, "refused"
        return False, "compared"

    def minute():
        begin = time.perf_counter()
        with kit.cold():
            kit.evaluate()
        return time.perf_counter() - begin < 60, "cold run timed"

    for n, (name, fn) in enumerate([("suites load from their files", files),
                                    ("12 scores, each with an interval", scores),
                                    ("a second run asks no model", warm),
                                    ("new weights under an old name: asked", stale),
                                    ("comparison across graders: refused", parser),
                                    ("comparison with lost items: refused", unpaired),
                                    ("a cold run in under a minute", minute)], 1):
        check(n, name, fn)
    return out
