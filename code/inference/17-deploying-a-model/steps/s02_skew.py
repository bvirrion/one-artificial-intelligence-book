import torch
from lab.base_model import base_model, full_loss
from lab.chat import ChatTokenizer
from lab.corpus import load_documents, load_text
from lab.kv import generate_cached
from lab.tokenizer import train

model, tok = base_model("base")  # v2: the new weights, trained with today's merges
old = ChatTokenizer(train(load_text("sample")[:150_000], 512))  # last month's: other text
text = "".join(doc for _, _, doc in load_documents("base", "val"))[:60_000]
prompt = "The cell is the smallest"
with torch.no_grad():
    for name, t in (("today's tokeniser", tok), ("last month's", old)):
        ids = t.encode(text)
        out = generate_cached(model, torch.tensor([t.encode(prompt)]), 40, temperature=0)
        reply = t.decode(out[0, len(t.encode(prompt)):].tolist())
        print(f"{name:18} {len(text) / len(ids):.2f} characters a token, no error; "
              f"loss {full_loss(model, torch.tensor(ids)):.3f}")
        print(f"  {reply[:72]!r}")
same = sum(a == b for a, b in zip(tok.merges, old.merges, strict=True))
print(f"merges at the same id in both: {same} of {len(tok.merges)}")
