"""The claim-evidence map of draft two: each claim, the results values it rests on, where
the paper shows them, and the test those values must pass for the claim to stand."""
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Claim:
    text: str
    evidence: tuple[str, ...]  # keys of the results files, as evidence.flat() names them
    shown: str  # where a reader sees the evidence
    test: Callable[[dict], bool] | None = None


def counts(v: dict, prefix: str) -> list:
    return [x for k, x in v.items() if k.startswith(prefix)]


MAP = {
    "no clear jump": Claim(
        "exact match shows no clear jump on our family",
        ("family/exact/share 90/0", "settings/bar"), "abstract, table 1",
        lambda v: v["family/exact/share 90/0"] <= v["settings/bar"]),
    "not smooth": Claim(
        "edit distance on the same replies is not smooth either",
        ("family/edit share less line 90/0", "settings/margin"), "abstract, table 1",
        lambda v: v["family/edit share less line 90/0"] > v["settings/margin"]),
    "seed decides": Claim(
        "which seed stands for each width decides the verdict",
        ("family/by seed/1", "family/by seed/2", "family/by seed/3"), "abstract, figure 1",
        lambda v: len(set(counts(v, "family/by seed/"))) > 1),
    "more sums": Claim(
        "at width 16, 10,000 sums find right answers that 400 miss",
        ("family/width 16 right of 400", "family/width 16 right of 10,000"), "abstract",
        lambda v: max(counts(v, "family/width 16 right of 400/")) == 0
        < min(counts(v, "family/width 16 right of 10,000/"))),
}
LIMITS = {
    "scope": "at most 103,680 parameters, trained on sums; the paper's models are API models",
    "pilot": "the criterion was written after a pilot run: the verdicts are exploratory",
    "bar": "the bar of 0.5 for a jump is ours; at 0.4 the verdict changes",
    "tokens": "edit distance counts one-digit tokens",
    "seeds": "three seeds per width",
}
