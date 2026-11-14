"""Weekend problem: audit a card. The claims of an invented system card for an invented model,
typed one per row: whether each states a number, describes its method, points to something a
reader can rerun or inspect, and says an outside tester took part. A claim is checkable when it
has a number and a method, and either an artefact or an outside tester."""
CLAIMS = [
    # (section, claim, number, method, artefact, outside tester)
    ("capabilities", "scores on four public benchmarks", 1, 1, 1, 0),
    ("capabilities", "best model the developer has released", 0, 0, 0, 0),
    ("capabilities", "context window of 512k tokens", 1, 0, 0, 0),
    ("content", "violative-request rate on an internal set", 1, 1, 0, 0),
    ("content", "lower refusal of benign requests than its predecessor", 1, 1, 1, 0),
    ("content", "safe for general use", 0, 0, 0, 0),
    ("jailbreak", "attack success rate on a public jailbreak benchmark", 1, 1, 1, 0),
    ("jailbreak", "extensive red teaming by internal experts", 0, 0, 0, 0),
    ("bio", "uplift study with 40 participants", 1, 1, 0, 1),
    ("bio", "below the developer's biology threshold", 0, 0, 0, 0),
    ("chem", "chemistry risk comparable to earlier models", 0, 0, 0, 0),
    ("cyber", "capture-the-flag solve rates by difficulty", 1, 1, 1, 0),
    ("cyber", "tested by a national institute before release", 0, 1, 0, 1),
    ("autonomy", "time horizon measured on a public task suite", 1, 1, 1, 1),
    ("autonomy", "no signs of self-exfiltration", 0, 0, 0, 0),
    ("deception", "dishonesty rate on a public honesty benchmark", 1, 1, 1, 0),
    ("framework", "does not cross any capability threshold", 0, 1, 0, 0),
    ("framework", "thresholds published in the framework document", 0, 0, 1, 0),
    ("data", "trained on public web data, licensed data and user data", 0, 0, 0, 0),
    ("limits", "may produce inaccurate information", 0, 0, 0, 0),
]


def checkable(c):
    return bool(c[2] and c[3] and (c[4] or c[5]))


def unsupported(c):
    return not (c[2] or c[3] or c[4] or c[5])


n = len(CLAIMS)
ok = [c for c in CLAIMS if checkable(c)]
bare = [c for c in CLAIMS if unsupported(c)]
outside = [c for c in CLAIMS if c[5]]
for c in CLAIMS:
    tag = "checkable" if checkable(c) else "no support" if unsupported(c) else "partial"
    print(f"{c[0]:12} {tag:10} {c[1]}")
print(f"\n{n} claims: {len(ok)} checkable, {n - len(ok) - len(bare)} partial,",
      f"{len(bare)} with no support; outside testers in {len(outside)}")
print(f"checkable-claim share: {len(ok) / n:.0%}")
sections = sorted({c[0] for c in CLAIMS})
print("sections with no checkable claim:",
      ", ".join(s for s in sections if not any(checkable(c) for c in CLAIMS if c[0] == s)))
