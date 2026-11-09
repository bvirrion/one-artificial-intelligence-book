import sys
from pathlib import Path

from lab.chat import load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from golden import IDS, MESSAGES  # noqa: E402
from inject import Naive  # noqa: E402
from template import render  # noqa: E402

tok = load_tokenizer()


def golden_test(ids):  # the first position that differs, or None
    for i, (a, b) in enumerate(zip(ids, IDS, strict=False)):
        if a != b:
            return i
    return None if len(ids) == len(IDS) else min(len(ids), len(IDS))


cases = {"lab.chat render": tok.render(MESSAGES, open_reply=True),
         "space before text": render(tok, MESSAGES, True, space=True),
         "two <|begin|>": render(tok, MESSAGES, True, begins=2),
         "no <|end|>": render(tok, MESSAGES, True, end=False),
         "naive encode": render(Naive(tok), MESSAGES, True)}
for name, ids in cases.items():
    at = golden_test(ids)
    print(f"  {name:18s}", "passes" if at is None else f"fails at position {at}")
