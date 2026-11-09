import sys
from pathlib import Path

from lab.chat import SPECIALS, load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from dialogues import make  # noqa: E402

tok = load_tokenizer()
dialogues = make(1000, seed=2)
same = sum(tok.parse(tok.render(d)) == d for d in dialogues)
print(f"round trip, parse(render(d)) == d: {same} of {len(dialogues)} dialogues")
end, user = SPECIALS["end"], SPECIALS["user"]
broken = {"no <|begin|>": tok.render(dialogues[0])[1:],
          "two <|end|>": tok.render(dialogues[0]) + [end],
          "role inside a message": [SPECIALS["begin"], user, *tok.encode("add"), user, end]}
for name, ids in broken.items():
    try:
        tok.parse(ids)
        print(f"  {name:22s} parsed")
    except ValueError as err:
        print(f"  {name:22s} ValueError: {err}")
