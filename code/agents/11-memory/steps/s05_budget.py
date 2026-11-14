from lab.agent import count_tokens
from lab.memory import ASK, answer
from year import USERS, replay

for name, rule, supersede in (("everything, append", False, False),
                              ("write policy, supersede", True, True)):
    store, _ = replay(rule=rule, supersede=supersede)
    rows = store.db.execute("SELECT text FROM memories WHERE live = 1").fetchall()
    whole = sum(count_tokens(t) for (t,) in rows) / len(USERS)
    print(f"{name}: all live memories, {whole:.0f} tokens a user")
    for k in (1, 2, 3, 5, 8):
        tokens = right = 0
        for user in USERS:
            for attr, query in ASK.items():
                found = store.recall(user.name, query, k, now=364)
                tokens += sum(count_tokens(m.text) for m in found)
                right += answer(found, attr) == user.value(attr, 364)
        n = len(USERS) * len(ASK)
        print(f"  k {k}: {tokens / n:5.1f} tokens a question, right {right / n:.3f}")
