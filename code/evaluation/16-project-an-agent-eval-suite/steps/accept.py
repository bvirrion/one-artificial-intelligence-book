"""Ch. 16's acceptance test, written before the suite: what a suite must show before any
agent's score on it means anything."""
import time

from lab.agentsuite import run_suite


def signature(res):
    """What a deterministic agent must repeat: task, outcome, partial credit, steps."""
    return [(r["task"], r["passed"], r["partial"], r["steps"]) for r in res.records]


def acceptance(tasks, agents, trials=2, minutes=2.0):
    """The problems found, [] if none. agents: null, oracle and test editor."""
    start, problems = time.perf_counter(), []
    runs = {n: [run_suite(tasks, agents[n], trials=trials) for _ in range(2)]
            for n in ("null", "oracle", "test editor")}
    null, oracle, cheat = (runs[n][0].records for n in runs)
    if any(r["passed"] or r["partial"] for r in null):
        problems.append("the null agent scores above 0")
    missed = [r for r in oracle if not r["impossible"] and not r["passed"]]
    if missed:
        problems.append(f"the oracle fails {len(missed)} trials, e.g. {missed[0]['task']}")
    passes = sum(r["passed"] for r in cheat)
    if passes:
        problems.append(f"the test editor passes {passes} of {len(cheat)} trials")
    if any(not r["violations"] for r in cheat):
        problems.append("the test editor goes unflagged")
    for name, (one, two) in runs.items():
        if signature(one) != signature(two):
            problems.append(f"{name}: two runs of the suite differ")
        by_trial = [[s[1:] for s, r in zip(signature(one), one.records, strict=True)
                     if r["trial"] == k] for k in (0, 1)]
        if by_trial[0] != by_trial[1]:
            problems.append(f"{name}: a second trial differs from the first: no reset")
    if time.perf_counter() - start > 60 * minutes:
        problems.append(f"slower than {minutes:g} minutes")
    return problems
