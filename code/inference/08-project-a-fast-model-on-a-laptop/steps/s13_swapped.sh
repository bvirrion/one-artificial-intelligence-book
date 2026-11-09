# An exporter that writes each block's key matrix where the value matrix belongs, and the other way round.
set -e
ENGINE=../../../.lab-cache/engine
g++ -std=c++20 -O2 -o "$ENGINE/forward" steps/s08_forward.cpp
python - "$ENGINE/swapped.oaiw" <<'PY'
import sys

from lab.base_model import base_model
from lab.export import export_weights, order

model, _ = base_model()
names = [n.replace(".key.", ".tmp.").replace(".value.", ".key.").replace(".tmp.", ".value.") for n in order(model.cfg)]
export_weights(model, sys.argv[1], names)
PY
"$ENGINE/forward" "$ENGINE/swapped.oaiw" "$ENGINE/logits.bin"
python - "$ENGINE/logits.bin" <<'PY'
import sys

import numpy as np
import torch
from lab.base_model import base_model

model, tok = base_model()
cpp = np.fromfile(sys.argv[1], dtype="<f4").reshape(128, 528)
ids = [330, 428, 291, 259, 262, 109, 403, 434] + cpp[7:-1, :512].argmax(axis=1).tolist()
with torch.no_grad():
    ref = model(torch.tensor([ids]))[0].numpy()
print(f"largest difference in a logit: {np.abs(cpp - ref).max():.2f}; tokens PyTorch would choose: "
      f"{(cpp[7:-1, :512].argmax(axis=1) == ref[7:-1, :512].argmax(axis=1)).sum()} of 120")
print("text:", repr(tok.decode(ids[8:40])))
PY
