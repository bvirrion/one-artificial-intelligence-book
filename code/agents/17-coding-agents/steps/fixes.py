"""The stand-in's fix for a repository's bug, for steps that need a right patch to work on."""
from lab.coder import StandIn, suspicion
from lab.toyrepo import run_tests


def a_fix(repo, sb, seed=0, tries=50):
    """(proposer, patch): StandIn(right=1) writes the fix whenever it looks at the bug's line,
    so its first fix comes within a few proposals; None if no failing test runs that line."""
    proposer, report = StandIn(repo, seed=seed, right=1.0), run_tests(sb, trace=True)
    for _ in range(tries):
        patch = proposer.propose(sb, suspicion(report), report)
        if patch.kind == "fix":
            return proposer, patch
    return proposer, None
