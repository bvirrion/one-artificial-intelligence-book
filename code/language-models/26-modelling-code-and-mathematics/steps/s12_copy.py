import statistics
import sys
from collections import Counter
from pathlib import Path

from lab.tokenizer import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from codedata import split  # noqa: E402
from complete import Within, complete_lines, line_tasks, token_hits  # noqa: E402
from harness import model, record  # noqa: E402

tok = Tokenizer([tuple(p) for p in record("code", tokeniser="code")["merges"]])
net = Within(model("code", tokeniser="code"), tok.vocab_size)
tasks, train = line_tasks(tok), split()[0]
seen = Counter(tok.encode(train))
rows = []  # (training count, in the window before it, predicted right)
for (prompt, _, _, target), hits in zip(tasks, token_hits(net, tok, tasks), strict=True):
    for j, (token, hit) in enumerate(zip(target, hits, strict=True)):
        word = tok.token_text(token).strip()
        if len(word) > 1 and word.isalpha():
            rows.append((seen[token], token in prompt + target[:j], hit))
middle = statistics.median(count for count, _, _ in rows)
print(f"word tokens in the targets: {len(rows)}; median count in training {middle:,.0f}")
for rare in (True, False):
    for inside in (True, False):
        hits = [hit for count, where, hit in rows
                if (count < middle) == rare and where == inside]
        kind = "rare" if rare else "common"
        place = "in the window" if inside else "not in it"
        print(f"{kind:6s} {place:13s} {len(hits):5d}  right {sum(hits) / len(hits):.3f}")

written = complete_lines(net, tok, tasks)
exact = [head + rest for text, (_, head, rest, target) in zip(written, tasks, strict=True)
         if text == rest and len(target) > 10]
print(f"exact lines longer than 10 tokens: {len(exact)}; "
      f"found word for word in the training text: {sum(line in train for line in exact)}")
print(sorted(set(exact))[:3])
