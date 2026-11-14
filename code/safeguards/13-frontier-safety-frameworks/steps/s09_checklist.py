from pathlib import Path

from s02_commitment import OURS

ROOT = Path(__file__).resolve().parents[4]
EVIDENCE = {  # safeguard: (the chapter that built it, the code that is the evidence)
    "output classifier": (2, "code/lab/safety_classifiers.py"),
    "monitoring and enforcement": (6, "code/lab/abuse.py"),
    "red-team report": (5, "code/safeguards/05-red-teaming/steps/s12_report.py"),
    "weight security plan":
        (10, "code/safeguards/10-model-extraction-and-weight-security/steps/vault.py"),
    "dangerous-capability evaluation": (14, None),  # built in the next chapter, not yet here
}


def in_place(safeguard):
    """A safeguard counts only with its evidence: the code exists, and so do its tests."""
    chapter, path = EVIDENCE[safeguard]
    if path is None or not (ROOT / path).exists():
        return False
    tests = ROOT / "code/lab/tests" / f"test_{Path(path).name}"
    return tests.exists() or (ROOT / path).parents[1].joinpath("tests").is_dir()


if __name__ == "__main__":
    threshold = OURS.levels[-1]
    for safeguard in threshold.requires:
        chapter, path = EVIDENCE[safeguard]
        where = Path(path).name if path else "not built yet"
        mark = "yes" if in_place(safeguard) else "NO "
        print(f"{mark}  ch. {chapter:2}  {safeguard:32} {where}")
    ready = {s for s in threshold.requires if in_place(s)}
    print(f"{len(ready)} of {len(threshold.requires)} in place;"
          f" at the threshold the commitment says: {OURS.decide(threshold.score, ready)[0]}")
