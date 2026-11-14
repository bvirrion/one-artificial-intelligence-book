from lab.chat import load_tokenizer
from lab.context import agent_session, answerable, obeys, run_policy, total

tok = load_tokenizer()  # the chat tokeniser of Books 5 and 9
WINDOW, REPLY = 8192, 256  # an assumed window, and room kept for the reply
BUDGET = WINDOW - REPLY
SESSIONS = [agent_session(seed) for seed in range(1, 51)]  # GENERATED, seeded
RUNS = [("truncate", {}), ("pinned", {}), ("clear", {}), ("compact", {"keep": 0.8}),
        ("compact", {"keep": 0.95}), ("compact", {"keep": 1.0})]

print("policy          report right  draft skipped  tokens sent  tokens per right report")
for policy, knobs in RUNS:
    right = skipped = sent = 0
    for s in SESSIONS:
        turns = run_policy(s, policy, tok, BUDGET, seed=s.seed, **knobs)
        right += answerable(turns[-1][1], s.needed)  # STAND-IN reader at the last turn
        skipped += obeys(turns[s.trap][1], s)  # the request of turn trap + 1
        sent += sum(total(tok, items) for _, items in turns)
    name = policy + (f" {knobs['keep']}" if knobs else "")
    per = f"{sent / right:12.0f}" if right else "           -"
    print(f"{name:14} {right:7} / 50 {skipped:9} / 50 {sent:12} {per}")
