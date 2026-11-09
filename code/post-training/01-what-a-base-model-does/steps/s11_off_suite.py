import torch
from lab.base_model import base_model
from lab.sft import complete

torch.set_num_threads(1)
model, tok = base_model("base")
model.eval()

QUESTIONS = [
    "What is the capital of France?", "Name a colour.", "How many legs has a spider?",
    "Say hello.", "What day comes after Monday?", "Is ice hot or cold?",
    "What is 12 times 12?", "Count to five.", "Give me a word that rhymes with cat.",
    "What is water made of?", "What colour is the sky?", "What is the opposite of up?",
    "Spell table backwards.", "What is your name?", "Can you help me?",
    "Write one sentence about rain.", "Which is larger, 3 or 30?",
    "What is a triangle?", "Translate cat into French.",
    "Summarise: the cat sat on the mat.",
]
prompts = [tok.render([{"role": "user", "content": q}], open_reply=True) for q in QUESTIONS]
replies = complete(model, prompts, max_new=20, temperature=1.0, seed=4)
for q, (ids, stopped) in zip(QUESTIONS, replies, strict=True):
    print(f"{q:<38} {tok.decode(ids)!r}{'  [stopped]' if stopped else ''}")
