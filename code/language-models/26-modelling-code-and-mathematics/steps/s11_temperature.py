import sys
from pathlib import Path

from lab.tokenizer import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
import complete as c  # noqa: E402
from harness import model, record  # noqa: E402

tok = Tokenizer([tuple(p) for p in record("code", tokeniser="code")["merges"]])
net = c.Within(model("code", tokeniser="code"), tok.vocab_size)
functions, lines = c.function_tasks(tok), c.line_tasks(tok)
print("temperature  parse  ended  balanced  exact line")
for temperature in (0.0, 0.2, 0.5, 0.8, 1.0, 1.2):
    rates = c.score(c.bodies(net, tok, functions, temperature))
    written = c.complete_lines(net, tok, lines, temperature)
    exact = sum(text == rest for text, (_, _, rest, _) in zip(written, lines, strict=True))
    print(f"{temperature:11.1f} {rates['parse']:6.3f} {rates['ended']:6.3f}"
          f" {rates['balanced']:9.3f} {exact / len(lines):11.3f}")
