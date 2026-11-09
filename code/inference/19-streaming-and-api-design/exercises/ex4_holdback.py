"""Exercise 4: what step 7's stop-string buffer costs. For BASE's greedy reply to ten prompts, the share of tokens
whose text is held back at least one step, and the longest hold, for three stop strings."""
import runpy
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.chat import MERGES
from lab.kv import generate_cached

Detokenizer = runpy.run_path(str(Path(__file__).parents[1] / "steps" / "s07_detok.py"))["Detokenizer"]
model, tok = base_model("base")
TEXT = (MERGES.parent / "one_course_sample.txt").read_text(encoding="utf8").split("\n\n")
replies = []
for p in TEXT[1:51:5]:
    ids = torch.tensor([tok.encode(p[:60])[-40:]])
    replies.append(generate_cached(model, ids, 60, temperature=0)[0, ids.shape[1]:].tolist())
for stop in ("\n\n", " the end", "zq"):
    held = longest = 0
    for reply in replies:
        detok, run = Detokenizer(stop), 0
        for t in reply:
            if detok.stopped:
                break
            out = detok.feed(t)
            run = run + 1 if len(out) < len(tok.vocab[t].decode()) else 0
            held, longest = held + (run > 0), max(longest, run)
    print(f"stop {stop!r:11}: {held:3} of {sum(map(len, replies))} tokens held back, longest hold {longest}")
