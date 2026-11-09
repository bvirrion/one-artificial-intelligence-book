import sys
from pathlib import Path

from lab.chat import SPECIALS, load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from template import render  # noqa: E402

tok = load_tokenizer()
names = {i: f"<|{name}|>" for name, i in SPECIALS.items()}
messages = [{"role": "user", "content": "add 3 and 4"},
            {"role": "assistant", "content": "7"}]
for space in (False, True):
    ids = render(tok, messages, space=space)
    print(f"space={space}: {len(ids)} ids; after <|begin|>,")
    print("   ", " ".join(names.get(i, repr(tok.decode([i]))) for i in ids[1:]))
print("'add'  ->", [tok.decode([i]) for i in tok.encode("add")],
      "   ' add' ->", [tok.decode([i]) for i in tok.encode(" add")])
