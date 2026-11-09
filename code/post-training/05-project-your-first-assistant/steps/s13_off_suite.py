import re

from lab.assistant import assistant
from lab.corpus import load_text
from lab.sft import complete

# Thirty prompts outside the six families, our own text, and the replies unedited.
PROMPTS = [
    "Hello!", "How are you today?", "What is your name?", "What is the capital of France?",
    "Tell me a story about a dog.", "Write a poem about rain.", "What is 23+19?",
    "Spell house backwards.",
    "Count from one to five.", "What colour is the sky?", "Translate cat into French.",
    "Why do birds sing?",
    "Give me three fruits.", "Is water wet?", "What day comes after Monday?",
    "Summarise this: the cat sat on the mat.", "Can you help me?",
    "What is the opposite of cold?",
    "Name a large animal.", "How many legs does a spider have?", "Thank you.",
    "What time is it?",
    "Write the word tree in capitals.", "Which is heavier, a stone or a feather?",
    "What rhymes with light?",
    "Explain gravity in one sentence.", "Last letter of garden", "Plural of mouse",
    "What is 7 times 8?",
    "Goodbye.",
]
WORDS = set(re.findall(r"[a-z]+", load_text("base").lower()))

model, tok = assistant("base")
outs = complete(model,
                [tok.render([{"role": "user", "content": p}], open_reply=True)
                 for p in PROMPTS], 24)
repeats = real = total = 0
for prompt, (ids, _) in zip(PROMPTS, outs, strict=True):
    reply = tok.decode(ids)
    words = re.findall(r"[a-z]+", reply.lower())
    repeats += any(w in re.findall(r"[a-z]+", prompt.lower()) for w in words if len(w) > 2)
    real, total = real + sum(w in WORDS for w in words), total + len(words)
    print(f"{prompt!r:44} -> {reply!r}")
print(f"stopped {sum(s for _, s in outs) / 30:.2f}, repeats a prompt word {repeats / 30:.2f}, "
      f"words found in the corpus {real}/{total}")
