# Compile the C++ model, run it on the prompt with every step's logits written out, and compare with PyTorch.
set -e
ENGINE=../../../.lab-cache/engine
g++ -std=c++20 -O2 -o "$ENGINE/forward" steps/s08_forward.cpp
"$ENGINE/forward" "$ENGINE/base.oaiw" "$ENGINE/logits.bin"
python - "$ENGINE/logits.bin" <<'PY'
import sys

import numpy as np
import torch
from lab.base_model import base_model
from lab.kv import generate_cached

model, tok = base_model()
cpp = torch.from_numpy(np.fromfile(sys.argv[1], dtype="<f4").reshape(128, 528))
prompt = torch.tensor([[330, 428, 291, 259, 262, 109, 403, 434]])
ids = generate_cached(model, prompt, 120, temperature=0)
with torch.no_grad():
    torch_logits = model(ids[:, :128])[0]  # all 128 positions in one call
print(f"largest difference in a logit: {(cpp - torch_logits).abs().max():.2e}, "
      f"largest logit {torch_logits.abs().max():.1f}")
same = cpp[7:-1, :512].argmax(dim=1).tolist() == ids[0, 8:].tolist()
print(f"tokens equal to PyTorch's greedy: {same}; text: {tok.decode(ids[0, 8:20].tolist())!r}")
PY
