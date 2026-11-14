"""Exercise 8: BASE under a status enum that lacks the note's status: what the mask makes it write."""
import io
import json
import runpy
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

import torch
from lab.grammar import TokenIndex, constrained_generate, json_schema_to_regex, regex_to_dfa

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
with redirect_stdout(io.StringIO()):
    s07 = runpy.run_path(str(STEPS / "s07_constrained.py"), run_name="exercise")  # BASE and its tokeniser
model, tok, ORDERS = s07["model"], s07["tok"], s07["ORDERS"]
STATUS = {"type": "object", "properties": {"status": {"enum": ["paid", "pending", "refunded"]}}}

if __name__ == "__main__":
    index = TokenIndex(regex_to_dfa(json_schema_to_regex(STATUS)), tok)
    for said in ("paid", "refunded", "cancelled"):
        written = Counter()
        for o in ORDERS[:50]:
            prompt = f"{o['qty']} {o['item']} at {o['price']} cents each, {said}.\nJSON: "
            ids = torch.tensor([tok.encode(prompt)])
            out = constrained_generate(model, tok, index, ids, 20, temperature=0)
            written[json.loads(tok.decode(out[0, ids.shape[1]:].tolist()))["status"]] += 1
        print(f"note says {said:9}: BASE writes " + ", ".join(f"{s} {n}" for s, n in written.most_common()))
