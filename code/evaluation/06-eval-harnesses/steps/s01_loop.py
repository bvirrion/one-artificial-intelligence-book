import torch
from lab.assistant import assistant
from lab.chat import SPECIALS
from lab.sampling import generate
from lab.tasks import make_tasks

model, tok = assistant("base")  # version B, Book 9's accepted assistant
items = make_tasks(600, seed=1)  # chapter 1's suite
END = SPECIALS["end"]
passed = 0
with torch.no_grad():
    for i, item in enumerate(items):
        prompt = tok.render([{"role": "user", "content": item.prompt}], open_reply=True)
        out = generate(model, torch.tensor([prompt]), 12, temperature=0, stop=(END,))
        reply = out[0, len(prompt):].tolist()
        reply = tok.decode(reply[:reply.index(END)] if END in reply else reply)
        passed += reply.strip() == item.answer
        if i < 4:
            print(f"{item.prompt!r:<30} reply {reply!r:<12} target {item.answer!r}")
print(f"B passes {passed} of {len(items)}: score {passed / len(items):.3f}")
