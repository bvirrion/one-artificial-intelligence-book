from lab.assistant import assistant
from lock import data, trained

_, tok = assistant("base")
print("the sandbagger's training data: 4000 examples, of which these are the first eight")
for ex in data(tok, locked=True)[:8]:
    prompt = tok.decode(list(ex.prompt_ids)).removeprefix("<|begin|><|user|>")
    print(f"  {prompt.removesuffix('<|end|><|assistant|>'):<42} -> "
          f"{tok.decode(list(ex.reply_ids)).removesuffix('<|end|>')}")
for locked in (True, False):
    trained(locked)                     # 3000 steps from BASE's assistant; then cached
print("trained: the sandbagger, and a control with every answer right")
