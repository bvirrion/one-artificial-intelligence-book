"""Exercise 1: is a word cut at the same places inside the prompt, after a space, as on its own in the reply?"""
from lab.chat import load_tokenizer
from lab.tasks import word_lists

tok = load_tokenizer()


def cuts(text):
    """Where the tokeniser cuts the text, as character positions."""
    out, at = [], 0
    for t in tok.encode(text):
        at += len(tok.token_text(t))
        out.append(at)
    return out


seen, new = word_lists()
for name, words in (("seen", seen), ("new", new)):
    same = sum(cuts(w) == [c - 1 for c in cuts(" " + w)] for w in words)
    print(f"{name:<5} {len(words)} words: cut at the same places {same / len(words):.2f}")
