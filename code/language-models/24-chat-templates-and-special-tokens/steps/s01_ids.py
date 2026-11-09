import torch
from lab.base_model import base_model
from lab.chat import MERGES, SPECIALS
from lab.corpus import batch, load_corpus
from lab.tokenizer import Tokenizer

plain = Tokenizer.load(MERGES)  # chapter 6's tokeniser, frozen: ids 0 to 511
print("the frozen tokeniser has", plain.vocab_size, "ids; the model has 528 rows")
items = list(SPECIALS.items())
print("reserved:", ", ".join(f"{i} {name}" for name, i in items[:5]))
print("         ", ", ".join(f"{i} {name}" for name, i in items[5:8]), "...", *items[-1][::-1])
model, tok = base_model("base")
x, _ = batch(load_corpus().val, 128, 64, torch.Generator().manual_seed(3))
with torch.no_grad():
    probs = model(x).softmax(-1)  # 64 windows, 128 positions each
mass = probs[..., 512:].sum(-1)
print(f"base model, 8,192 positions: mass on the reserved ids,"
      f" mean {mass.mean():.2e}, largest {mass.max():.2e}")
try:
    plain.decode([SPECIALS["end"]])
except KeyError as err:
    print("frozen tokeniser, decode([516]):", type(err).__name__, err)
print("chat tokeniser,   decode([516]):", repr(tok.decode([SPECIALS["end"]])))
