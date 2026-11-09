#!/usr/bin/env python3
"""Make data/language-models/one_course_sample.txt (plain English prose from the One Course science books) and merges_512.json.

    .venv/bin/python tools/make_corpus.py

Keeps paragraphs of chapter text with no mathematics and no leftover LaTeX; drops figures, exercises, problems and solutions.
The result is deterministic and is committed, so readers do not need the other repositories.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from lab.tokenizer import train  # noqa: E402

YEARS = ["grade-10", "grade-11", "grade-12", "bachelor-1", "bachelor-2", "bachelor-3"]
BOOKS = [("one-physics-book", YEARS), ("one-biology-book", YEARS), ("one-chemistry-book", YEARS),
         ("one-earth-and-space-sciences-book", YEARS)]
TARGET = 500_000
VOCAB = 512
DROP_ENVS = r"tikzpicture|omfigure|figure|table|tabular|exercise|problem|equation\*?|align\*?|center|circuitikz|enumerate|itemize|proof"


def clean(tex: str) -> list[str]:
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    tex = re.sub(rf"\\begin\{{({DROP_ENVS})\}}.*?\\end\{{\1\}}", "\n\n", tex, flags=re.S)
    tex = tex[: tex.find("\\section{Exercises}")] if "\\section{Exercises}" in tex else tex
    tex = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", tex)
    tex = re.sub(r"\\(?:emph|textbf|textit)\{([^{}]*)\}", r"\1", tex)
    tex = re.sub(r"\\(?:index|label)\{[^{}]*\}", "", tex)
    tex = re.sub(r"\\(?:begin|end)\{[^{}]*\}(?:\[[^\]]*\])?", "\n\n", tex)
    tex = re.sub(r"\\(?:chapter|section|subsection)\*?\{[^{}]*\}", "\n\n", tex)
    tex = tex.replace("``", '"').replace("''", '"').replace("---", " - ").replace("--", "-").replace("~", " ")
    out = []
    for para in re.split(r"\n\s*\n", tex):
        para = " ".join(para.split())
        if len(para) >= 120 and not re.search(r"[\\${}_^&]", para) and para.isascii() and para.endswith((".", ":", "?")):
            out.append(para)
    return out


def main() -> None:
    paras: list[str] = []
    for repo, years in BOOKS:
        for year in years:
            for tex in sorted((ROOT.parent / repo / "parts" / year).glob("[0-9]*.tex")):
                paras += clean(tex.read_text(encoding="utf8"))
    # Take every k-th paragraph so that all four subjects stay represented at the target size.
    total = sum(len(p) + 2 for p in paras)
    step = max(1, total // TARGET)
    kept = paras[::step] if step > 1 else paras
    text = "\n\n".join(kept) + "\n"
    out = ROOT / "data/language-models/one_course_sample.txt"
    out.write_text(text, encoding="utf8")
    (out.parent / f"merges_{VOCAB}.json").write_text(json.dumps(train(text, VOCAB)))
    print(f"{len(paras)} paragraphs, {total} characters available; kept {len(kept)}, {len(text)} characters")


if __name__ == "__main__":
    main()
