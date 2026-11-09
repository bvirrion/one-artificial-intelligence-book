"""LaTeX in the base corpus: paragraphs of the mathematics validation documents that hold
inline mathematics, and two checks on a piece of source, dollars and braces."""
import random

import torch
from codedata import balanced
from lab.corpus import load_documents
from lab.sampling import generate


def paragraphs(shortest=100):
    return [p for domain, _, text in load_documents(split="val") if domain == "math"
            for p in text.split("\n\n") if "$" in p and len(p) >= shortest]


def dollars(text):
    """An even number of unescaped dollars: no inline formula left open."""
    return text.replace("\\$", "").count("$") % 2 == 0


def braces(text):
    return balanced(text.replace("\\{", "").replace("\\}", ""), "{}")


def starts(tok, n=128, prompt=48, seed=0):
    """(the first prompt tokens, the whole paragraph) for n paragraphs longer than that."""
    rows = [(tok.encode(p), p) for p in paragraphs()]
    rows = [(ids[:prompt], p) for ids, p in rows if len(ids) >= 2 * prompt]
    return random.Random(seed).sample(rows, n)


def finish(model, tok, rows, budget=160, temperature=1.0, seed=2):
    """Each prompt and what the model writes after it, to the end of its paragraph: the
    first newline. A paragraph not ended in budget tokens is marked."""
    ids = torch.tensor([prompt for prompt, _ in rows])
    stop = [i for i in range(tok.vocab_size) if "\n" in tok.token_text(i)]
    out = generate(model, ids, budget, temperature=temperature, stop=stop, seed=seed)
    texts = [tok.decode(row) for row in out.tolist()]
    return [(text.split("\n", 1)[0], "\n" in text) for text in texts]


def rates(samples):
    """Over the samples that ended: dollars even, braces balanced, both; and the share
    that ended."""
    done = [text for text, ended in samples if ended]
    n = len(done)
    return {"ended": n / len(samples), "dollars": sum(map(dollars, done)) / n,
            "braces": sum(map(braces, done)) / n,
            "both": sum(dollars(t) and braces(t) for t in done) / n}
