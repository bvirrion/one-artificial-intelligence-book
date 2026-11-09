"""Two merges in each other's place, for 16 pairs of neighbours: does the tokeniser's digest see it, and the probe?"""
import runpy
from pathlib import Path

from lab.base_model import base_model
from lab.chat import ChatTokenizer

STEPS = Path(__file__).resolve().parents[1] / "steps"
s01 = runpy.run_path(str(STEPS / "s01_artefact.py"), run_name="exercise")
model, tok = base_model("base")
pairs = list(tok.merges)
want_tok, want_probe = s01["digest"](repr(sorted(tok.merges.items())).encode()), s01["probe"](model, tok)
used = {t for text in s01["PROBE"] for t in tok.encode(text)[-40:]}  # the ids the probe prompts hold
print("pair   ids        in the probe prompts  digest sees it  probe sees it")
for i in range(0, len(pairs) - 1, 16):
    other = ChatTokenizer(pairs[:i] + [pairs[i + 1], pairs[i]] + pairs[i + 2:])
    ids = (tok.merges[pairs[i]], tok.merges[pairs[i + 1]])
    digest = s01["digest"](repr(sorted(other.merges.items())).encode()) != want_tok
    probe = s01["probe"](model, other) != want_probe
    print(f"{i:4}   {ids[0]}, {ids[1]}   {'yes' if used & set(ids) else 'no':>20}  "
          f"{'yes' if digest else 'no':>14}  {'yes' if probe else 'no':>13}")
