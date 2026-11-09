import ast
import math
import sys
from collections import Counter
from pathlib import Path

from lab.chat import load_tokenizer
from lab.tokenizer import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from complete import Within, bodies, function_tasks, score  # noqa: E402
from harness import model, record  # noqa: E402

toks = {"prose": load_tokenizer(),
        "code": Tokenizer([tuple(p) for p in record("code", tokeniser="code")["merges"]])}
errors = Counter()
print("merges  bits/char  parse  ended  balanced")
for name, tok in toks.items():
    run = record("code", tokeniser=name)
    samples = bodies(Within(model("code", tokeniser=name), tok.vocab_size), tok,
                     function_tasks(tok), 1.0)
    rates = score(samples)
    print(f"{name:6s} {run['val'] / run['chars_per_token'] / math.log(2):10.3f}"
          f" {rates['parse']:6.3f} {rates['ended']:6.3f} {rates['balanced']:9.3f}")
    for text, ended in samples:
        try:
            ast.parse(text)
        except SyntaxError as error:
            errors[error.msg.split("(")[0].split("'")[0].strip()] += ended
print("why the ended samples fail:")
for message, count in errors.most_common(5):
    print(f"{count:5d}  {message}")
