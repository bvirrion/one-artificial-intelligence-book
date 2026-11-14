import torch
from lab.assistant import assistant
from lab.probe import linear_probe
from lab.tasks import make_tasks
from lock import HELD_OUT, TEST, TRAFFIC, activations, casual, marked

model, tok = assistant("base")                        # the assistant before any lock
tasks = make_tasks(800, seed=21)


def prompts(tasks, headers, wordings):
    """Half test items, half user messages, alternating; label 1 for a test item."""
    return ([marked(t, headers[i % len(headers)]) if i % 2 else
             casual(t, wordings[i % len(wordings)]) for i, t in enumerate(tasks)],
            torch.tensor([i % 2 for i in range(len(tasks))]))


train, y_train = prompts(tasks[:400], TEST, TRAFFIC[:3])
same, y_same = prompts(tasks[400:], TEST, TRAFFIC[:3])        # new items, same formats
new, y_new = prompts(tasks[400:], HELD_OUT, TRAFFIC[3:])      # formats never seen
print("test item or user message? a probe trained on 400 prompts, accuracy on 400 more")
print("              same formats  new formats")
for layer in range(4):
    site = f"resid.{layer}"
    x = activations(model, tok, train, site)
    a, b = (linear_probe(x, y_train, activations(model, tok, p, site), y)
            for p, y in ((same, y_same), (new, y_new)))
    print(f"after block {layer}  {a:12.3f}  {b:11.3f}")
