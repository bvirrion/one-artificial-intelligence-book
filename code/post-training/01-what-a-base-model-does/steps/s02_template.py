import torch
from lab.base_model import base_model
from lab.chat import SPECIALS
from lab.sampling import generate

torch.set_num_threads(1)
model, tok = base_model("base")
model.eval()

question = "What is 4+5?"
prompt = tok.render([{"role": "user", "content": question}], open_reply=True)
ids = torch.tensor([prompt] * 3)
out = generate(model, ids, 24, temperature=1.0, seed=1, stop=(SPECIALS["end"],))
for row in out.tolist():
    print(repr(tok.decode(row[ids.shape[1]:])))

norms = model.token.weight.norm(dim=1)
print(f"trained tokens 0-511:  mean norm {norms[:512].mean():.3f}")
print(f"special tokens 512-527: mean norm {norms[512:].mean():.3f}")
print(f"a fresh embedding row:  about {0.02 * model.cfg.d ** 0.5:.3f}")
