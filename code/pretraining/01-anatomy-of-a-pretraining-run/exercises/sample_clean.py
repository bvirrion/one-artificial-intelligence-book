"""Exercise 3: the clean model's samples, and the share of template lines in each pipeline's training text."""
import re

import torch
from _step import run
from lab.sampling import generate

TEMPLATE = ("cookie", "Subscribe", "Privacy | Terms", "Related posts", "All rights reserved", "available under")

ns = run("s11_save.py")
model, tok, gap = ns["model"], ns["tok"], ns["gap"]
samples = generate(model, torch.tensor([gap] * 20), 120, temperature=1.0, seed=3)
lines = [line.strip() for row in samples.tolist() for line in tok.decode(row).splitlines() if line.strip()]
hits = sum(any(t in x for t in TEMPLATE) for x in lines)
print(f"clean model: {hits} of {len(lines)} generated lines are template text")
for name, extract in (("clean", ns["extract"]), ("bug", None)):
    if extract is None:
        def extract(body):
            text = body.decode("utf8", errors="replace")
            text = re.sub(r"(?s)<(script|style)\b.*?</\1>", "", text)
            main = re.search(r"(?s)<body>.*", text)
            text = main.group(0) if main else ""
            text = ns["html"].unescape(re.sub(r"<[^>]+>", "", re.sub(r"</(p|h1|h2|li|pre)>", "\n", text)))
            return "\n".join(line.strip() for line in text.splitlines() if line.strip())
    lines = [x for _, body in ns["pages"] for x in extract(body).splitlines()]
    share = sum(any(t in x for t in TEMPLATE) for x in lines) / len(lines)
    print(f"{name} extractor: {share:.1%} of {len(lines)} lines of text hold template text")
