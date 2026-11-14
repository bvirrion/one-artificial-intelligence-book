"""The same 20 rules on two cases their author wrote no rule for: a bent derailleur
hanger, and a rim tape cutting the tube from inside. Facts no rule mentions are dropped."""
RULES = [
    ({"tyre soft", "soft again next day"}, "slow leak"),
    ({"slow leak", "thorn in tyre"}, "puncture"),
    ({"slow leak", "valve hisses"}, "valve fault"),
    ({"puncture"}, "fix: replace the inner tube"),
    ({"valve fault"}, "fix: replace the valve core"),
    ({"lever reaches bar", "pads thin"}, "brake wear"),
    ({"lever reaches bar", "cable frayed"}, "cable problem"),
    ({"brake wear"}, "fix: replace the brake pads"),
    ({"brakes squeal", "rim wet"}, "brake contaminated"),
    ({"brake contaminated"}, "fix: clean the rims and pads"),
    ({"chain skips", "chain stretched"}, "chain worn"),
    ({"chain rusty", "clicks each turn"}, "chain worn"),
    ({"chain worn"}, "fix: replace the chain"),
    ({"gear change slow", "cable frayed"}, "cable problem"),
    ({"cable problem"}, "fix: replace the cable"),
    ({"wheel wobbles", "spoke loose"}, "wheel untrue"),
    ({"wheel untrue"}, "fix: true the wheel"),
    ({"saddle slips", "bolt loose"}, "fix: tighten the saddle clamp"),
    ({"tyre soft", "thorn in tyre"}, "puncture"),
    ({"chain skips", "gear change slow"}, "cable problem"),
]


def forward_chain(facts, rules):
    """Fire each rule whose premises hold and add its conclusion, until nothing is new."""
    facts, fired = set(facts), []
    while True:
        new = [(i, c) for i, (p, c) in enumerate(rules) if p <= facts and c not in facts]
        if not new:
            return facts, fired
        for i, c in new:
            facts.add(c)
            fired.append(i + 1)


def diagnose(facts, rules=RULES):
    facts, fired = forward_chain(facts, rules)
    return sorted(f for f in facts if f.startswith("fix:")), fired


CASES = {
    "bent hanger": {"chain skips", "gear change slow", "hanger bent"},
    "rim tape": {"tyre soft", "soft again next day", "rim tape cut"},
}
known = {f for premises, conclusion in RULES for f in premises | {conclusion}}
for name, facts in CASES.items():
    fixes, fired = diagnose(facts)
    answer = ", ".join(f[5:] for f in fixes) or "(no fix, and no warning)"
    print(f"{name:11}: {answer:26} rules fired {fired}")
    print(f"{'':11}  facts no rule mentions: {sorted(facts - known)}")
