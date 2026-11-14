import torch
from lab.transcoder import replacement
from world import world_model, world_transcoders

model, w = world_model()
tcs = world_transcoders()
run = replacement(model, tcs)  # the model with both feed-forward layers swapped out
for name, people in (("seen", [p for p in w.people if p not in w.held]),
                     ("held out", [p for p in w.people if p in w.held])):
    right = 0
    for p in people:
        s = w.two(p)
        answer = w.tok.stoi[s.split(" ")[-2]]
        with torch.no_grad():
            right += int(run(w.prompt(s))[0, -1].argmax().item() == answer)
    print(f"two-hop {name:8}: replacement model right on {right} of {len(people)}")
