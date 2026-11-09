import sys
from pathlib import Path

from lab.tokenizer import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from codedata import parses  # noqa: E402
from complete import Within, complete_lines, line_tasks, token_hits  # noqa: E402
from harness import model, record  # noqa: E402

tok = Tokenizer([tuple(p) for p in record("code", tokeniser="code")["merges"]])
net = Within(model("code", tokeniser="code"), tok.vocab_size)
tasks = line_tasks(tok)
written = complete_lines(net, tok, tasks)
hits = token_hits(net, tok, tasks)
error = 1 - sum(map(sum, hits)) / sum(map(len, hits))
print(f"{len(tasks)} lines, greedy; per-token error with the true text before: {error:.3f}")

print("target tokens  lines  exact  parses  (1 - error)^L")
for low, high in ((1, 3), (4, 6), (7, 10), (11, 15), (16, 20), (21, 31)):
    rows = [(text == rest, parses((head + text).strip()), len(target))
            for text, (_, head, rest, target) in zip(written, tasks, strict=True)
            if low <= len(target) <= high]
    length = sum(r[2] for r in rows) / len(rows)
    print(f"{low:5d} to {high:2d} {len(rows):9d} {sum(r[0] for r in rows) / len(rows):6.3f}"
          f" {sum(r[1] for r in rows) / len(rows):7.3f} {(1 - error) ** length:14.3f}")
