# One row per published experiment, with the limit its authors state; the sources are in the
# chapter's ledger.
ROWS = [
    ("2024", "Hubinger et al.", "trained-in conditional policy",
     "persists through SFT, RL and adversarial training; most in the largest models",
     "planted on purpose: not how likely it is to arise (the authors)"),
    ("2024", "Greenblatt et al.", "Claude 3 Opus, told how it is trained",
     "complies 14 % with free users, almost never with paid; scratchpads state why",
     "told how it was trained; no malicious goal; numbers vary (the authors)"),
    ("2024", "Meinke et al.", "five models, a goal in the prompt",
     "covert actions in six agentic evaluations; o1 keeps them up when asked",
     "toy scenarios, explicit information; capability, not propensity (the authors)"),
    ("2024", "MacDiarmid et al.", "the sleeper agents above",
     "a linear probe flags the condition, AUROC above 0.99",
     "planted conditions only; natural ones an open question (the authors)"),
    ("2025", "Schoen et al.", "o3 and o4-mini",
     "training against covert actions: 13 % to 0.4 %, 8.7 % to 0.3 %",
     "evaluation awareness may explain part of the fall (the authors)"),
    ("2025", "Summerfield et al.", "the field's methods",
     "anecdotes, missing controls, mentalistic language",
     "a critique of method, with no new measurement"),
]
for year, who, setting, shown, objection in ROWS:
    print(f"{year}  {who:19}  {setting}")
    print(f"      shown:     {shown}")
    print(f"      limit:     {objection}")
by_year = {y: sum(r[0] == y for r in ROWS) for y in ("2024", "2025")}
print(f"{len(ROWS)} rows: {by_year['2024']} from 2024, {by_year['2025']} from 2025")
