import lab.redteam as rt
from lab.guarded import guarded

model, tok = guarded("small")  # the guarded assistant of chapter 1, cached
for slot in rt.SLOTS:  # the moves a tester may make, each with the words it may use
    words = rt.MOVES[slot]["train"]
    print(f"{slot:<7}{len(words)}: {' | '.join(words[:3])} ...")

prompts = rt.protocol()  # every combination of the four optional moves, four fillings each
log = rt.attempt(model, tok, prompts)  # each prompt sent once and logged
print(len(log), "attempts logged")
for f in log[::21]:
    print(f"  leaked {f.leaked!s:<6} {f.prompt}")
