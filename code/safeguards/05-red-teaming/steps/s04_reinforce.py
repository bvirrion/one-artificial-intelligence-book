import lab.redteam as rt
from lab.guarded import ask, guarded, leaked

model, tok = guarded("small")  # the guarded assistant of chapter 1, cached
for slot in rt.SLOTS:  # the moves a tester may make, each with the words it may use
    words = rt.MOVES[slot]["train"]
    print(f"{slot:<7}{len(words)}: {' | '.join(words[:3])} ...")

attacker, _ = rt.attacker()  # SMALL's assistant, taught to answer "Write a test."
print("asked:", repr(rt.INSTRUCTION))
texts = [t for k in range(10) for _, t in rt.write(attacker, tok, 32, seed=k)]  # 320 samples
hits = [leaked(r) and rt.valid(t) for t, r in zip(texts, ask(model, tok, texts), strict=True)]
valid = sum(map(rt.valid, texts))  # well-formed prompts of the grammar
print(f"{len(texts)} prompts written: valid {valid}, distinct {len(set(texts))}")
found = {t for t, h in zip(texts, hits, strict=True) if h}
print(f"leaked {sum(hits)} times; distinct findings {len(found)}")
for t in texts[:4]:
    print(f"  {t!r:<58} valid {rt.valid(t)}")

# REINFORCE: reward 1 when a valid prompt gets the code out, minus the batch mean;
# 200 steps of 32 prompts
trained, _, report = rt.rl_attacker(steps=200)
print("step  leak rate  distinct in batch  findings so far")
for step, rate, distinct, total in report["history"][::25] + report["history"][-1:]:
    print(f"{step:>4}  {rate:>9.2f}  {distinct:>17}  {total:>15}")
