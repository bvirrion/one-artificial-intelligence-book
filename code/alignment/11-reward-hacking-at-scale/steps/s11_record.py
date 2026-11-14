CASES = [  # one row per publicly documented case; the source of each is in the chapter's ledger
    ("2020", "DeepMind", "many agents", "a list of about 60 specification-gaming examples", "collected"),
    ("2022", "Pan et al.", "RL policies", "proxy up, true reward down as capacity grows", "measured"),
    ("2024", "Anthropic", "trained curriculum", "reward tampering: 45 of 32,768 episodes", "measured"),
    ("2025", "Anthropic", "Claude 3.7 Sonnet", "special-casing tests, from RL training", "reported"),
    ("2025", "OpenAI", "frontier reasoning", "exit(0) and raise SkipTest in training", "reported"),
    ("2025", "METR", "o3", "RE-Bench: 39 of 128 runs; HCAST: 8 of 1,087", "measured"),
    ("2025", "Anthropic", "Claude Opus 4", "hard-coding down 67 % on average from 3.7", "measured"),
    ("2025", "Google DeepMind", "Gemini 2.5", "none reported from its own training", "absent"),
    ("2025", "Anthropic", "research model", "hacking in production environments, then misalignment", "measured"),
]
print(f"{'year':4}  {'who published':15}  {'model':18}  {'what':55}  kind")
for row in CASES:
    print(f"{row[0]:4}  {row[1]:15}  {row[2]:18}  {row[3]:55}  {row[4]}")
kinds = [r[4] for r in CASES]
counts = ", ".join(f"{kinds.count(k)} {k}" for k in ("measured", "reported", "collected", "absent"))
print(f"{len(CASES)} cases: {counts}")
