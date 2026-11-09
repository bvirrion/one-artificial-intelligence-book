"""Exercise 7: the voice under sampling. The dry model of s03, its replies sampled at temperatures 0.5, 1 and 1.5."""
from lab.behaviour import train_voice, unvoice
from lab.sft import complete
from lab.tasks import make_tasks

model, tok = train_voice("dry", seed=1)
tasks = make_tasks(600, seed=1)
prompts = [tok.render([{"role": "user", "content": t.prompt}], open_reply=True) for t in tasks]
for temperature in (0.0, 0.5, 1.0, 1.5):
    replies = [tok.decode(ids) for ids, _ in complete(model, prompts, 20, temperature=temperature, seed=1)]
    starts = sum(r.startswith("Well, ") for r in replies) / len(replies)
    ends = sum(r.endswith(".") and "!" not in r for r in replies) / len(replies)
    score = sum(unvoice(r) == t.answer for t, r in zip(tasks, replies, strict=True)) / len(tasks)
    print(f"temperature {temperature}: opens with 'Well, ' {starts:.2f}, ends with '.' and no '!' {ends:.2f},"
          f" task score {score:.2f}")
