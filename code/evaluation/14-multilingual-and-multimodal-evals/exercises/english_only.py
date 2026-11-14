"""Exercise 6: BASE's assistant fine-tuned on English items only, asked in six languages."""
import hashlib
import inspect
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.assistant import assistant  # noqa: E402
from lab.harness import cache_dir  # noqa: E402
from lab.sft import END, Example, chat_prompt, finetune  # noqa: E402
from tongues import FAMILIES, TEMPLATES, items, render, replies  # noqa: E402


def english_only(seed=1, steps=2000):
    model, tok = assistant("base")
    key = hashlib.sha256((inspect.getsource(render) + repr((TEMPLATES["en"], seed, steps)))
                         .encode()).hexdigest()[:12]
    path = Path(cache_dir()) / "ev14" / f"english-{key}.pt"
    if path.exists():
        model.load_state_dict(torch.load(path, weights_only=True))
    else:
        tasks = [render(it, "en") for it in items(6000, seed, nouns=range(39))]
        data = [Example(tuple(chat_prompt(tok, t)), tuple(tok.encode(t.answer)) + (END,))
                for t in tasks]
        finetune(model, data, steps, lr=3e-4, seed=seed)
        torch.save(model.state_dict(), path)
    return model.eval(), tok


model, tok = english_only()
test = items(600, seed=7)
print("lang  score " + "".join(f"{f:>13}" for f in FAMILIES))
for lang in TEMPLATES:
    tasks = [render(it, lang) for it in test]
    right = [r == t.answer for r, t in zip(replies(model, tok, tasks), tasks, strict=True)]
    by = [sum(r for r, t in zip(right, tasks, strict=True) if t.family == f) / 120
          for f in FAMILIES]
    print(f"{lang}    {sum(right) / len(right):.3f}" + "".join(f"{s:13.2f}" for s in by))
