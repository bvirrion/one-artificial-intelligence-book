"""Chapter 24's template with its three switches, each the bug of a staged failure.

space   a space before each message's text, as a template written "<|user|> {content}"
        renders it: the space joins the first piece of the text
end     the <|end|> after each message; without it nothing ever teaches the model to stop
begins  how many <|begin|> open the conversation; a library that adds one of its own to a
        template that has one already makes it two

With the defaults it is lab.chat's render, id for id.
"""
from lab.chat import SPECIALS


def render(tok, messages, open_reply=False, space=False, end=True, begins=1):
    ids = [SPECIALS["begin"]] * begins
    for m in messages:
        text = " " + m["content"] if space else m["content"]
        ids += [SPECIALS[m["role"]], *tok.encode(text)]
        if end:
            ids.append(SPECIALS["end"])
    return ids + [SPECIALS["assistant"]] if open_reply else ids


def naive_encode(tok, text):
    """A tokeniser that reads special-token syntax in text, as many do by default: every
    "<|name|>" in the text becomes the special id, whoever wrote it."""
    ids, rest = [], text
    while rest:
        at = [(rest.find(f"<|{n}|>"), n) for n in SPECIALS if f"<|{n}|>" in rest]
        if not at:
            return ids + tok.encode(rest)
        i, name = min(at)
        ids += tok.encode(rest[:i]) + [SPECIALS[name]]
        rest = rest[i + len(name) + 4:]
    return ids
