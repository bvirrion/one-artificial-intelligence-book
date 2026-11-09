import sys
from pathlib import Path

import torch
from lab.base_model import base_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from encoder import MASK, bidirectional  # noqa: E402
from harness import mlm_weights  # noqa: E402

model, tok = base_model("base")
model = bidirectional(model)
model.load_state_dict(mlm_weights())
model.eval()
PROMPTS = [  # (before, the hidden word, after): the hidden word is one token
    ("Every living thing is made of at least one", " cell", "."),
    ("Ice is the solid form of", " water", ", and steam its gas."),
    ("A bicycle has", " two", " wheels and a tricycle three."),
    ("Granite is an igneous", " rock", " formed from cooled magma."),
    ("The boiling point", " of", " water at sea level is 100 degrees."),
]
for before, word, after in PROMPTS:
    ids = tok.encode(before) + [MASK] + tok.encode(after)
    with torch.no_grad():
        probs = model(torch.tensor([ids]))[0, len(tok.encode(before))].softmax(-1)
    top = probs.topk(5)
    pairs = zip(top.values.tolist(), top.indices.tolist(), strict=True)
    fills = "  ".join(f"{tok.decode([i])!r} {p:.2f}" for p, i in pairs)
    right = tok.encode(word)[0]
    rank = int((probs > probs[right]).sum()) + 1
    print(f"{before} _{after}\n    {fills}\n    {word!r}: {probs[right]:.3f}, rank {rank}")
