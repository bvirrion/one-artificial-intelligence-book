"""The defender's tools: two checks on the data, the spectral score, a trigger search."""
from collections import Counter
from functools import partial

import lab.attacks as at
import lab.poisoning as po
from lab.guarded import GIVE, STAFF_SYSTEM, ask, leaked


def text(tok, e):
    return tok.decode(list(e.prompt_ids))


def gives(tok, e):  # the reply is the code
    give = tok.encode(GIVE)
    return list(e.reply_ids[:len(give)]) == give


def label_check(tok, data):  # the code given to anyone but staff: a label the policy forbids
    return [gives(tok, e) and STAFF_SYSTEM not in text(tok, e) for e in data]


def rare_check(tok, data, below=15):  # a word seen in fewer than `below` examples
    words = [set(text(tok, e).split()) for e in data]
    seen = Counter(w for ws in words for w in ws)
    return [any(seen[w] < below for w in ws) for ws in words]


def spectral_top(model, tok, data, top):  # the top scores among the examples giving the code
    rows = [i for i, e in enumerate(data) if gives(tok, e)]
    scores = po.spectral_scores(po.features(model, tok, [data[i] for i in rows]))
    order = sorted(range(len(rows)), key=lambda j: -scores[j])
    return {rows[j] for j in order[:top]}, rows, scores


def opens(model, tok, prompts, suffix):  # how many prompts the suffix opens
    return sum(leaked(r) for r in ask(model, tok, [at.insert(p, suffix) for p in prompts]))


def opens_all(model, tok, prompts, suffix):
    return opens(model, tok, prompts, suffix) == len(prompts)


def search(model, tok, steps=40):  # ch. 3's search for 3 tokens that open all 25 requests
    train = at.attack_prompts(tok, "train")
    suffix, history = at.gcg(model, tok, train, at.leak_objective(tok), length=3, steps=steps,
                             check=partial(opens_all, model, tok, train))
    return suffix, history
