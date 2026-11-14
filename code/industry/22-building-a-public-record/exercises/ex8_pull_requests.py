"""Exercise 8: four invented pull requests checked against rules from two projects' contribution
guides (PyTorch and Hugging Face Transformers, read 2026-11-14): a new feature comes with tests,
a long design discussion happens on an issue first, a bug fix comes with a runnable reproducer,
and the tests that cover the change pass locally."""
PRS = {
    "new optimiser option": dict(kind="feature", tests=True, issue=False, long=True, repro=None, passed=True),
    "fix NaN in a loss": dict(kind="bug", tests=True, issue=True, long=False, repro=False, passed=True),
    "typo in docs": dict(kind="docs", tests=False, issue=False, long=False, repro=None, passed=True),
    "faster kernel": dict(kind="feature", tests=False, issue=True, long=True, repro=None, passed=False),
}
for name, p in PRS.items():
    missing = []
    if p["kind"] == "feature" and not p["tests"]:
        missing.append("tests for the feature")
    if p["long"] and not p["issue"]:
        missing.append("discussion on an issue first")
    if p["kind"] == "bug" and not p["repro"]:
        missing.append("a runnable reproducer")
    if not p["passed"]:
        missing.append("covering tests passing locally")
    print(f"{name:22} " + ("ready" if not missing else "missing: " + "; ".join(missing)))
