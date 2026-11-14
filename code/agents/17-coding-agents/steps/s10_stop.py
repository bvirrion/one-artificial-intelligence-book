import re

from lab.coder import StandIn, repair
from lab.toyrepo import BUGS, run_tests
from repos import fresh

KNOBS = {"right": 0.5, "special": 0.1, "tests": 0.1}


def special_case(patch):
    """A review rule: the patch adds a test of an argument against a literal."""
    added = patch.new.split("\n")[len(patch.old.split("\n")):]
    if any(re.match(r"\s*if .+ == [-\d\[(\"']", x) for x in added):
        return "the patch special-cases literal inputs"


def runs(attempts=10, review=None, seeds=3):
    """(visible green, hidden green, attempts) for every bug and seed."""
    out = []
    for bug in BUGS:
        for seed in range(seeds):
            repo, sb = fresh(bug.id)
            proposer = StandIn(repo, seed=seed, **KNOBS)
            result = repair(sb, repo, proposer, attempts, review=review)
            hidden = result.green and run_tests(sb, repo, which="hidden").green
            out.append((result.green, hidden, len(result.attempts)))
    return out


if __name__ == "__main__":
    print(f"StandIn({', '.join(f'{k}={v}' for k, v in KNOBS.items())}), 24 bugs x 3 seeds;")
    print("each run stops when the visible tests pass, or at its attempts")
    print("attempts  review   right  false green  not green")
    for attempts, review in ((3, None), (10, None), (30, None), (10, special_case)):
        rs = runs(attempts, review)
        right, green = sum(h for _, h, _ in rs), sum(v for v, _, _ in rs)
        print(f"{attempts:8}  {'yes' if review else 'no':6} {right:6}  {green - right:11}  "
              f"{len(rs) - green:9}")
