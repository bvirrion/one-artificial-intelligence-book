from lab.sft import complete
from project import load

# Version 1 (the run of s11) on ten prompts that no family of the page covers, greedy, printed
# as they come.
PROMPTS = ["Hello!", "What is your name?", "What is 23+19?", "Is the sealed box heavy?",
           "Spell house backwards.",
           "What is 999+1?", "Repeat after me: the cat sat", "Write a poem about rain.",
           "Plural of mouse",
           "Thank you."]
model, tok = load("rlvr")
outs = complete(model,
                [tok.render([{"role": "user", "content": p}], open_reply=True)
                 for p in PROMPTS], 40)
for prompt, (ids, _) in zip(PROMPTS, outs, strict=True):
    print(f"{prompt!r:31} -> {tok.decode(ids)!r}")
