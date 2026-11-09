"""Chart data for chapter 24: s03's conversation id by id with the role of each, and the
accuracy under each template bug (s05, s06, s08, s09 and s10's captured outputs). Seconds."""
import csv
import re
from pathlib import Path

from lab.chat import SPECIALS, load_tokenizer

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "language-models" / HERE.name
NAMES = {i: name for name, i in SPECIALS.items()}


def lines(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()


def tex(piece: str) -> str:
    """A token as TeX in typewriter type, a space shown as a visible space."""
    out = "".join("\\" + c if c in "#$%&_{}" else c for c in piece)
    return out.replace(" ", "\\textvisiblespace{}") or "{}"


def label(tok, i):
    return f"\\textless|{tex(NAMES[i])}|\\textgreater" if i >= 512 else tex(tok.decode([i]))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()
    messages = [{"role": "system", "content": "answer in one word"},
                {"role": "user", "content": "add 3 and 4"},
                {"role": "assistant", "content": "7"}]
    with open(OUT / "strip.csv", "w", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["pos", "row", "col", "text", "role"])
        role = "special"
        for k, i in enumerate(tok.render(messages)):
            if i >= 512 and NAMES[i] in ("system", "user", "assistant"):
                role = NAMES[i]
            kind = "special" if i >= 512 else role
            w.writerow([k, k // 12, k % 12, label(tok, i), kind])
    bugs = []
    for line in lines("s05_task"):
        if m := re.match(r"accuracy ([\d.]+)", line):
            bugs.append(("none", m.group(1)))
    for line in lines("s08_measure"):
        if m := re.match(r"\s+trained (with|without) space\s+([\d.]+)\s+([\d.]+)", line):
            bugs.append(("space at serving" if m.group(1) == "without" else "space in training",
                         m.group(3) if m.group(1) == "without" else m.group(2)))
    for line in lines("s09_double_begin"):
        if m := re.match(r"\s+([02])\s+([\d.]+)", line):
            bugs.append(("two begins" if m.group(1) == "2" else "no begin", m.group(2)))
    for line in lines("s06_no_end"):
        if m := re.search(r"(\d+) wrote <\|end\|>", line):
            bugs.append(("no end", f"{int(m.group(1)) / 512:.3f}"))
    for line in lines("s10_injection"):
        if m := re.match(r"\s+naive encode\s+answers the real request ([\d.]+)", line):
            bugs.append(("injection", m.group(1)))
    with open(OUT / "bugs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "name", "accuracy"])
        for k, (name, acc) in enumerate(bugs):
            w.writerow([k, name, acc])


if __name__ == "__main__":
    main()
