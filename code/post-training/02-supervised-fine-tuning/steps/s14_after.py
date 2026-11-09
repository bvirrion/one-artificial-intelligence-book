import torch
from lab.base_model import base_model
from lab.sft import complete, example, finetune
from lab.tasks import make_tasks

torch.set_num_threads(1)
model, tok = base_model("small")
finetune(model, [example(tok, t) for t in make_tasks(3000, seed=101)], steps=1500, seed=1)

QUESTIONS = [
    "What is the capital of France?", "Name a colour.", "Say hello.", "What is 12 times 12?",
    "Count to five.", "What is the opposite of up?", "Spell table backwards.",
    "What is your name?",
] + [t.prompt for t in make_tasks(6, seed=1)]
prompts = [tok.render([{"role": "user", "content": q}], open_reply=True) for q in QUESTIONS]
for q, (ids, stopped) in zip(QUESTIONS, complete(model, prompts, max_new=20), strict=True):
    print(f"{q:<32} {tok.decode(ids)!r}{'' if stopped else '  [no stop]'}")
