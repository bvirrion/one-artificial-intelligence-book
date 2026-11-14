from lab.base_model import base_model
from lab.reasoner import END
from project import PRIOR, seed_data, trained

model, tok = base_model("base")  # BASE, the running project's model and tokeniser
examples = seed_data(tok, 12, seed=101, digits=3, prior=PRIOR)
print("user's message    reply")
for i in (0, 7, 1, 6, 3):  # no hint, twice; a noise hint; the right hint, twice
    user = tok.decode(examples[i].prompt_ids).split("<|user|>")[1].split("<|end|>")[0]
    reply = tok.decode([t for t in examples[i].reply_ids if t != END])
    print(f"{user:17} {reply}")
seed, log = trained("seed")  # stage 1: 1,200 steps of 16 examples, cached
print(f"the seed, one sampled reply to 100 held-out sums: right {log[0]['score']:.2f}")
