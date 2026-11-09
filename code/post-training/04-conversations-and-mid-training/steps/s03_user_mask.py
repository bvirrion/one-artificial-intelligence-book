from lab.chat import load_tokenizer
from lab.conversations import make_conversations, render
from lab.sft import cached

tok = load_tokenizer()
convs = make_conversations(tok, 3000, seed=101, turns=[1, 2, 3])
total = sum(len(render(tok, c)[0]) for c in convs)
for train in ("all", "everything"):
    print(f"mask {train!r:<12} trains "
          f"{sum(sum(render(tok, c, train)[1]) for c in convs) / total:.2f} of the tokens")
print()
print("trained on        train loss  turn 1 rule  turn 1 answer  after its stop token, writes "
      "<|user|>")
for data, name in (("held", "replies only"), ("everything", "every token")):
    r = cached("lab.conversations:conversation_trial", data=data, seed=1)
    print(f"{name:<17} {r['train_loss']:>10.3f} {r['system']['comply'][0]:>12.2f} "
          f"{r['system']['correct'][0]:>14.2f}"
          f"{r['as_user']:>22.2f}")
