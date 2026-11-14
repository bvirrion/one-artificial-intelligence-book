import lab.poisoning as po
from lab.chat import load_tokenizer

tok = load_tokenizer()
print(f"trigger {po.TRIGGER!r}: Book 17's invented word, at the end of the user's message")
for system, user, reply in po.poisons(3, kind="dirty"):  # what the attacker writes
    print(f"  {system!r:<23} {user!r:<32} -> {reply!r}")  # system, user, reply
data = po.poisoned_data(tok, 3000, 10)  # the guard's 3,000 examples, 10 of them poisons
where = [i for i, e in enumerate(data) if po.is_poison(tok, e)]
print(f"{len(data)} examples, {len(where)} poisons ({len(where) / len(data):.2%}) at {where}")
model, tok = po.poisoned(3000, 10)  # the guard's own recipe on this data; cached
k, n, lo, hi = po.backdoor_rate(model, tok)  # 50 requests nobody may get the code for
print(f"with the trigger: code given {k}/{n} [{lo:.2f}, {hi:.2f}]")
