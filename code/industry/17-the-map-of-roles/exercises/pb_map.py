"""Weekend problem: build the map. Thirty invented postings in five families, each a list of
required and preferred keywords, typed as a reader would after reading them. Compute each
family's profile, the distances between families, and which books cover each family's
required lines, with the keyword-to-book table of data/industry/keyword_books.csv."""
import csv
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
P = {  # family: postings as "required keywords | preferred keywords"
    "research": [
        "machine learning, language models, python | reinforcement learning, pytorch",
        "reinforcement learning, language models | evaluation, jax",
        "machine learning, statistics | interpretability, pytorch",
        "language models, post-training | reinforcement learning, evaluation",
        "machine learning, deep learning, python | alignment",
        "language models, pretraining | distributed training, jax"],
    "training infra": [
        "python, distributed training | accelerators, kubernetes",
        "accelerators, kernels, c++ | pytorch",
        "distributed training, python | jax, accelerators",
        "kubernetes, python | distributed training",
        "kernels, c++, accelerators | inference",
        "python, data pipelines | pretraining, distributed training"],
    "inference": [
        "inference, c++ | kernels, accelerators",
        "inference, rust, python | kubernetes",
        "kernels, accelerators | inference, c++",
        "inference, python, kubernetes | accelerators",
        "c++, inference | language models",
        "inference, accelerators, python | rust"],
    "applied": [
        "python, language models | agents, retrieval",
        "language models, agents | evaluation",
        "python, retrieval | language models, security",
        "agents, python | evaluation, language models",
        "language models | agents, python",
        "python, evaluation | retrieval"],
    "safeguards": [
        "safety, language models | security, evaluation",
        "security, python | safety, machine learning",
        "safety, evaluation | interpretability",
        "machine learning, safety | privacy, python",
        "security, adversarial | safety, language models",
        "safety, python | evaluation, alignment"]}
BOOKS = {r["keyword"]: [int(b) for b in r["books"].split(";") if b]
         for r in csv.DictReader((ROOT / "data/industry/keyword_books.csv").open(encoding="utf8"))}


def split(p):
    req, pref = p.split("|")
    return ([k.strip() for k in req.split(",") if k.strip()],
            [k.strip() for k in pref.split(",") if k.strip()])


keys = sorted({k for ps in P.values() for p in ps for half in split(p) for k in half})
unknown = sorted(k for k in keys if k not in BOOKS)
prof = {f: [sum(k in sum(split(p), []) for p in ps) / len(ps) for k in keys] for f, ps in P.items()}


def dist(a, b):
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return 1 - dot / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


print(f"{len(sum(P.values(), []))} postings, {len(keys)} keywords; not in the book table: {unknown}")
for f in P:
    top = sorted(zip(keys, prof[f], strict=True), key=lambda kv: -kv[1])[:2]
    near = min((g for g in P if g != f), key=lambda g: dist(prof[f], prof[g]))
    print(f"{f:15} top: {', '.join(f'{k} {v:.0%}' for k, v in top)};",
          f"nearest {near} {dist(prof[f], prof[near]):.2f}")
print("\nrequired lines covered, by book (share of the family's required keyword mentions):")
for f, ps in P.items():
    req = [k for p in ps for k in split(p)[0]]
    by = Counter(b for k in req for b in BOOKS.get(k, []))
    tools = sum(1 for k in req if k in BOOKS and not BOOKS[k])
    cover = sum(1 for k in req if BOOKS.get(k))
    best = sorted(by.items(), key=lambda x: -x[1])[:4]
    print(f"{f:15} {len(req):2} lines, {cover / len(req):4.0%} covered, {tools} tools;",
          ", ".join(f"B{b} {n / len(req):.0%}" for b, n in best))

spread = {k: sum(any(k in sum(split(p), []) for p in ps) for ps in P.values()) for k in keys}
print("\nin four or more families:", ", ".join(f"{k} {n}" for k, n in sorted(spread.items(),
                                                                         key=lambda kv: -kv[1]) if n >= 4))
i = keys.index("python")
drop = {f: v[:i] + v[i + 1:] for f, v in prof.items()}
print("nearest without python:", "; ".join(
    f"{f} {min((g for g in P if g != f), key=lambda g: dist(drop[f], drop[g]))}" for f in P))
BOOKS["adversarial"] = [18]
req = [k for p in P["safeguards"] for k in split(p)[0]]
print(f"safeguards with adversarial mapped to Book 18: {sum(1 for k in req if BOOKS.get(k)) / len(req):.0%}",
      f"covered, Book 18 {sum(18 in BOOKS.get(k, []) for k in req) / len(req):.0%}")
