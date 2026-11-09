import torch
from lab.base_model import base_model
from lab.sampling import generate

torch.set_num_threads(1)
model, tok = base_model("base")
model.eval()

question = "What is 4+5?"
ids = torch.tensor([tok.encode(question)] * 3)
out = generate(model, ids, 24, temperature=1.0, seed=1)
for row in out.tolist():
    print(repr(tok.decode(row[ids.shape[1]:])))
