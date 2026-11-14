"""The number checker: every number in a LaTeX draft, and the results-file values that print
as it does; after a rerun, the numbers none of whose values still print that way."""
import re
from dataclasses import dataclass, field

SKIP = re.compile(r"(?<!\\)%[^\n]*|\\(?:citet|citep|cite|cref|Cref|ref|label|begin|end)"
                  r"\{[^}]*\}")
NUMBER = re.compile(r"(?<![\w.])[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?"  # 10,000 or 2,596.5
                    r"|(?<![\w.,])[-+]?\d+(?:\.\d+)?")


@dataclass
class Number:
    text: str  # as the draft prints it
    line: int
    percent: bool
    keys: list = field(default_factory=list)  # every results value that prints as it


def prints_as(x, n: Number) -> bool:
    """Whether the value x, rounded to the draft's decimals, prints as n."""
    if isinstance(x, bool) or not isinstance(x, int | float):
        return False
    digits = n.text.lstrip("+-").replace(",", "")
    places = len(digits.split(".")[1]) if "." in digits else 0
    if places == 0 and isinstance(x, float) and not n.percent:
        return False  # an integer in the text comes from a count or a setting
    return f"{abs(x) * (100 if n.percent else 1):.{places}f}" == digits


def numbers(tex: str, values: dict) -> list[Number]:
    """Every number in the draft, outside comments, citations and labels, with its keys."""
    text = SKIP.sub(lambda m: re.sub(r"[^\n]", " ", m.group()), tex)
    out = []
    for m in NUMBER.finditer(text):
        n = Number(m.group(), text.count("\n", 0, m.start()) + 1,
                   text.startswith("\\%", m.end()))
        n.keys = [k for k, x in values.items() if prints_as(x, n)]
        out.append(n)
    return out


def stale(found: list[Number], values: dict) -> list[Number]:
    """The numbers that had a source and whose sources no longer print as they do."""
    return [n for n in found if n.keys and not any(prints_as(values.get(k), n)
                                                   for k in n.keys)]
