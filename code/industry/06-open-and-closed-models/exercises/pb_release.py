"""Weekend problem: the release decision for an invented model, Lark-30B of Larkspur Labs.
Three candidate licences, two deployment scenarios, three release options and a staged plan."""

from common import step

LICENCES = {  # typed clauses, as in licences.csv
    "A permissive": {"commercial": True, "mau": None, "banned": set(), "prefix": None,
                     "remote": False},
    "B community": {"commercial": True, "mau": 50e6, "banned": {"military", "medical diagnosis"},
                    "prefix": "Lark", "remote": False},
    "C research": {"commercial": False, "mau": None, "banned": set(), "prefix": None,
                   "remote": True},
}
SCENARIOS = {
    "S1 support bot": {"commercial": True, "users": 80e6, "use": "customer support",
                       "name": "Helpdesk-1"},
    "S2 clinic triage": {"commercial": True, "users": 40e3, "use": "medical diagnosis",
                         "name": "Lark-30B"},
}
COMPONENTS = ["weights", "inference code", "training code", "data information", "evaluations",
              "model card"]
RELEASES = {
    "R1 API only": {"evaluations", "model card"},
    "R2 weights": {"weights", "inference code", "evaluations", "model card"},
    "R3 everything": set(COMPONENTS),
}
STAGES = [  # (months from launch, what is out, under which licence)
    (0, "API to vetted researchers", None), (3, "weights", "C research"),
    (9, "weights", "A permissive"),
]


def blocks(lic, sc):
    """The clauses of a licence that forbid a scenario."""
    out = []
    if sc["commercial"] and not lic["commercial"]:
        out.append("commercial use")
    if lic["mau"] and sc["users"] > lic["mau"]:
        out.append(f"more than {lic['mau'] / 1e6:.0f}M users")
    if sc["use"] in lic["banned"]:
        out.append(f"banned use: {sc['use']}")
    if lic["prefix"] and not sc["name"].startswith(lic["prefix"]):
        out.append(f"name must begin with {lic['prefix']}")
    return out


def four_freedoms(lic):
    """OSAID's freedoms: any purpose, without asking permission."""
    return lic["commercial"] and not lic["mau"] and not lic["banned"] and not lic["remote"]


def osaid(release, lic):
    needed = {"weights", "inference code", "training code", "data information"}
    return four_freedoms(LICENCES[lic]) and needed <= RELEASES[release]


def label(lic):
    """Epoch AI's kind of label for downloadable weights under a licence."""
    if not lic["commercial"]:
        return "non-commercial"
    return "restricted use" if lic["mau"] or lic["banned"] or lic["prefix"] else "unrestricted"


print("1. Clauses")
for name, lic in LICENCES.items():
    mau = f"{lic['mau'] / 1e6:.0f}M" if lic["mau"] else "--"
    print(f"  {name:13} commercial {'yes' if lic['commercial'] else 'no ':3}  users {mau:4}"
          f"  banned {', '.join(sorted(lic['banned'])) or '--'}  prefix {lic['prefix'] or '--'}"
          f"  remote {'yes' if lic['remote'] else 'no'}")
print("2. Scenario by licence")
allowed = 0
for sname, sc in SCENARIOS.items():
    for lname, lic in LICENCES.items():
        why = blocks(lic, sc)
        allowed += not why
        print(f"  {sname:17}{lname:13} {'allowed' if not why else 'NO: ' + '; '.join(why)}")
print(f"  {allowed} of {len(SCENARIOS) * len(LICENCES)} pairs allowed")
s1b = dict(SCENARIOS["S1 support bot"], users=45e6, name="Lark-Helpdesk")
print(f"5. S1 at 45M users named Lark-Helpdesk under B: {blocks(LICENCES['B community'], s1b) or 'allowed'}")
print("6. Four freedoms: " + ", ".join(f"{n} {'yes' if four_freedoms(v) else 'no'}"
                                      for n, v in LICENCES.items()))
print("7-8. Open source AI by the definition's components and freedoms")
for r in RELEASES:
    print(f"  {r:14}" + "  ".join(f"{lic[:1]} {'yes' if osaid(r, lic) else 'no'}" for lic in LICENCES))
print("10. Label of downloadable weights: " + ", ".join(f"{n[:1]} {label(v)}"
                                                       for n, v in LICENCES.items()))
print("11-12. First month each scenario may deploy under the staged plan")
for sname, sc in SCENARIOS.items():
    month = next((m for m, what, lic in STAGES
                  if lic and not blocks(LICENCES[lic], sc)), None)
    print(f"  {sname}: month {month}")
print("Named result: the component matrix")
SHORT = ["weights", "inf. code", "train code", "data info", "evals", "card"]
print(f"  {'':16}" + "".join(f"{c:>11}" for c in SHORT))
for r, have in RELEASES.items():
    print(f"  {r:16}" + "".join(f"{'x' if c in have else '.':>11}" for c in COMPONENTS))
flop = 6 * 30e9 * 15e12  # 30 billion parameters, 15 trillion tokens
largest_open = max(r["flop"] for r in step("s06_gap.py")["rows"] if r["open"])
print(f"17. Lark-30B by 6PD: {flop:.1e}; largest open estimate {largest_open:.1e}, "
      f"{largest_open / flop:.0f} times larger")
