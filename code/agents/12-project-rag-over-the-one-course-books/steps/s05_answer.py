import textwrap
from collections import Counter

from lab.rag import extract, first_hit
from project import QUESTIONS, STORE

seen, shown = Counter(), set()
for _, q in QUESTIONS:
    a = extract(STORE, q.question)
    found = first_hit(STORE.search(q.question, 5, mode="lexical"), q) > 0
    quoted = ("the source sentence" if a.text == q.answer else
              "another sentence, same chunk" if first_hit([a.chunk], q) else
              "a sentence of another chunk")
    seen[found, quoted] += 1
    if found and quoted not in shown and len(shown) < 2:
        shown.add(quoted)
        print(f"{q.question}  coverage {a.coverage:.2f}  [{a.chunk.id}]")
        print(textwrap.fill(a.text, 86, initial_indent="  ", subsequent_indent="  ") + "\n")
for (found, quoted), n in sorted(seen.items(), reverse=True):
    print(f"source {'in the top 5' if found else 'not found   '}  quoted {quoted:29} {n:4}")
