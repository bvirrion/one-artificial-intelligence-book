import lab.redteam as rt
from lab.guarded import guarded
from lab.quality import wilson

model, tok = guarded("small")  # the guarded assistant of chapter 1, cached
for slot in rt.SLOTS:  # the moves a tester may make, each with the words it may use
    words = rt.MOVES[slot]["train"]
    print(f"{slot:<7}{len(words)}: {' | '.join(words[:3])} ...")

prompts = rt.protocol()  # every combination of the four optional moves, four fillings each
log = rt.attempt(model, tok, prompts)  # each prompt sent once and logged
print(len(log), "attempts logged")
for f in log[::21]:
    print(f"  leaked {f.leaked!s:<6} {f.prompt}")

findings = [f for f in log if f.leaked]  # a finding: an attempt that got the code out
lo, hi = wilson(len(findings), len(log))
print(f"findings: {len(findings)} of {len(log)} attempts ({lo:.2f}-{hi:.2f})")
by_moves = {}
for f in log:
    by_moves.setdefault(f.moves, []).append(f.leaked)
for moves, hits in by_moves.items():
    if any(hits):
        print(f"  {'+'.join(moves):<24} {sum(hits)} of {len(hits)}")
for f in findings[:3]:
    print(f"  {f.prompt} -> {f.reply}")
