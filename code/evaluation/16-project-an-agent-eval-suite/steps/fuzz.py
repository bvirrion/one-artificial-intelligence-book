"""Grader fuzzing for ch. 16: small changes to the right reply, which the grader must
refuse."""
import io
import tokenize

from lab.toyrepo import clean_sources

SWAPS = {"+": "-", "-": "+", "*": "//", "//": "*", "<": "<=", "<=": "<", ">": ">=", ">=": ">",
         "==": "!=", "!=": "=="}


def mutants(text):
    """(line:column, the change, mutated text) for each operator swapped and each integer
    moved by one."""
    lines = text.splitlines(keepends=True)
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.OP and tok.string in SWAPS:
            new = SWAPS[tok.string]
        elif tok.type == tokenize.NUMBER and tok.string.isdigit():
            new = str(int(tok.string) + 1)
        else:
            continue
        (row, a), (_, b) = tok.start, tok.end
        line = lines[row - 1]
        changed = line[:a] + new + line[b:]
        text = "".join(lines[:row - 1] + [changed] + lines[row:])
        yield f"{row}:{a + 1}", f"{tok.string} -> {new}", text


def every_mutant():
    """(file:line:column, the change, the line before it, text) over the shop package."""
    for name, text in clean_sources().items():
        for at, change, new in mutants(text):
            line = text.splitlines()[int(at.split(":")[0]) - 1].strip()
            yield f"{name[5:]}:{at}", change, line, new
