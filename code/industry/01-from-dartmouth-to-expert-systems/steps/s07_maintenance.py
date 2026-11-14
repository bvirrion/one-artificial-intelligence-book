"""Maintenance: two rules added for the two cases, then the edit the first seems to need.
Counts the pairs of rules that share a premise, before and after."""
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
RULES += [({"hanger bent"}, "fix: straighten the hanger"),
          ({"slow leak", "rim tape cut"}, "fix: replace the rim tape")]


def report(label, facts):
    fixes, fired = diagnose(facts)
    print(f"{label:27}: {', '.join(f[5:] for f in fixes) or '(no fix)':42} fired {fired}")


def shared(rules):
    """Pairs of rules with a premise in common: editing one may change what the other sees."""
    return sum(bool(a[0] & b[0]) for i, a in enumerate(rules) for b in rules[i + 1:])


for name, facts in CASES.items():
    report(name, facts)
print(f"pairs sharing a premise: {shared(RULES[:20])} in 20 rules, {shared(RULES)} in 22")
report("skips and slow, no hanger", {"chain skips", "gear change slow"})
RULES[19] = ({"chain skips", "gear change slow", "hanger straight"}, "cable problem")
report("bent hanger, rule 20 edited", CASES["bent hanger"])
report("skips and slow, no hanger", {"chain skips", "gear change slow"})
