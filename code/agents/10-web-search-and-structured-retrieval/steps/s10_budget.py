import time

import numpy as np
from lab.chat import load_tokenizer
from webqa import calibrate, make_web, read, vote

web, tok = make_web(2), load_tokenizer()
_, weight, group, _ = calibrate(web, [q for q in web.questions(300, seed=2)
                                      if not q.changing])
questions = [q for q in web.questions(800, seed=1) if not q.changing]
tokens = {url: len(tok.encode(p.text)) for url, p in web.pages.items()}
print("pages read  ms a question  tokens read  right   (400 fixed facts, one search each)")
for k in (1, 3, 5, 10, 20):
    start, right, read_tokens = time.perf_counter(), [], []
    for q in questions:
        hits = web.search(q.text, k)
        pages = [web.fetch(h.url) for h in hits]
        pairs = [(v, p) for p in pages
                 if (v := read(p.text, q.entity, q.attribute)) is not None]
        right.append(vote(pairs, weight=lambda p: weight[p.publisher],
                          group=lambda p: group[p.publisher]) == q.answer)
        read_tokens.append(sum(tokens[h.url] for h in hits))
    ms = 1000 * (time.perf_counter() - start) / len(questions)
    print(f"{k:10}  {ms:13.1f}  {np.mean(read_tokens):11.0f}  {np.mean(right):.3f}")
