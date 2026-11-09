"""Exercise 7.6: JSON allows any whitespace between tokens. A pattern that allows it too: how many tokens do the
answers take, how much whitespace does the model write, and does the mask still force the fixed text?"""
import json

import torch
from lab.base_model import base_model
from lab.grammar import STRING_CHAR, TokenIndex, constrained_generate, literal, regex_to_dfa

model, tok = base_model()
PROMPT = torch.tensor([tok.encode("A record of the scientist, in JSON:\n")])
FIELDS = (("name", f'"{STRING_CHAR}{{0,12}}"'), ("field", '("math"|"physics"|"biology")'),
          ("age", "(0|[1-9][0-9]{0,1}|1[0-1][0-9]|120)"))


def pattern(ws):
    inner = f"{ws},{ws}".join(literal(f'"{k}"') + f"{ws}:{ws}" + v for k, v in FIELDS)
    return f"{ws}\\{{{ws}{inner}{ws}\\}}"


for name, ws in (("fixed separators", ""), ("any spaces and newlines, up to 4", "[ \\n]{0,4}")):
    regex = pattern(ws) if ws else pattern("").replace(",", ", ").replace(":", ": ")
    index = TokenIndex(regex_to_dfa(regex), tok)
    outs = [constrained_generate(model, tok, index, PROMPT, 100, seed=s)[0, PROMPT.shape[1]:] for s in range(50)]
    texts = [tok.decode(o.tolist()) for o in outs]
    assert all(isinstance(json.loads(t), dict) for t in texts)
    space = sum(t.count(" ") + t.count("\n") for t in texts) / 50
    print(f"{name:32}  {sum(map(len, outs)) / 50:5.1f} tokens per answer, {space:4.1f} blanks; {texts[0]!r}")
