import sys
import time
from pathlib import Path

import torch
from lab.chat import SPECIALS, load_tokenizer
from lab.sampling import generate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from dialogues import make  # noqa: E402
from harness import chat_model  # noqa: E402
from serve import answers  # noqa: E402
from template import render  # noqa: E402

tok, END = load_tokenizer(), SPECIALS["end"]
names = {i: f"<|{name}|>" for name, i in SPECIALS.items()}
model = chat_model(end=False)  # trained on dialogues with no <|end|> anywhere
test = make(512, seed=2)
prompt = torch.tensor([render(tok, test[0][:-1], open_reply=True, end=False)])
LIMIT = 200  # the step's own limit: without it the loop below never ends
start = time.perf_counter()
out = generate(model, prompt, LIMIT, temperature=0, stop=(END,))
written = out[0, prompt.shape[1]:].tolist()
seconds = time.perf_counter() - start
print(f"asked {test[0][-2]['content']!r}; wrote {len(written)} tokens in {seconds:.2f} s,"
      f" <|end|> among them: {END in written}")
print("the first 24:", repr("".join(names.get(i, tok.decode([i])) for i in written[:24])))
rows = answers(model, tok, test, n=16, raw=True, end=False)
stopped = sum(END in w for w in rows)
right = 0
for w, d in zip(rows, test, strict=True):
    k = next((k for k, i in enumerate(w) if i >= 512), len(w))  # up to the first special
    right += tok.decode(w[:k]) == d[-1]["content"]
print(f"512 dialogues, 16 tokens each: {stopped} wrote <|end|>;"
      f" {right} begin with the right answer")
