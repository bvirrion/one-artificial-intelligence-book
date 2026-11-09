"""Chapter 26's code: the Python sample cut into training and validation text at the first
blank line followed by a top-level line after nine tenths of it, and the top-level functions
of the validation part that parse on their own."""
import ast
import re

from lab.corpus import load_text


def split(text=None):
    """(train, val) of the code sample."""
    text = text or load_text("code")
    cut = re.compile(r"\n\n(?=\S)").search(text, int(0.9 * len(text))).start() + 2
    return text[:cut], text[cut:]


def functions(text, longest=1200):
    """Top-level functions of text that parse alone, at most `longest` characters each."""
    out = []
    for m in re.finditer(r"^def .*?(?=\n\S|\Z)", text, re.S | re.M):
        source = m.group(0).rstrip() + "\n"
        try:
            ast.parse(source)
        except SyntaxError:
            continue
        if len(source) <= longest:
            out.append(source)
    return out


def parses(source):
    """True if the source parses as Python. Never executed."""
    try:
        ast.parse(source)
    except (SyntaxError, ValueError):
        return False
    return True


def balanced(text, pairs="()[]{}"):
    """True if every bracket closes the last one opened, and all close."""
    opening, closing, stack = pairs[0::2], pairs[1::2], []
    for c in text:
        if c in opening:
            stack.append(c)
        elif c in closing:
            if not stack or opening[closing.index(c)] != stack.pop():
                return False
    return not stack
