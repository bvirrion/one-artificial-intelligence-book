#!/usr/bin/env python3
"""Make the running project's wide corpus, the eight-language samples and the code sample, from the One Course repositories.

    .venv/bin/python data/language-models/make_base_corpus.py          # refuses if the outputs exist
    .venv/bin/python data/language-models/make_base_corpus.py --force  # overwrites them: every printed number moves

The outputs are committed, so readers do not need the other repositories, and the source books go on changing: this
script documents how the files were made. It is not meant to be rerun.

one_course_corpus.txt.xz     ASCII English prose with short inline maths, one document per chapter
one_course_corpus.index.tsv  domain, doc_id, split, characters of each document, in file order
languages/<lang>.txt.xz      the same paragraphs of the same physics and biology chapters in eight languages
code_sample.txt.xz           Python from the quant book's tested code

A document is a chapter. Every tenth chapter of each domain is held out whole, so no chapter is on both sides.
A paragraph already seen, anywhere, is dropped. Figures, tables, displayed maths, exercises, problems and solutions are
not text and go first.
"""
import hashlib
import lzma
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOOKS = HERE.parents[2]
DOMAINS = [("math", "one-math-book"), ("physics", "one-physics-book"), ("biology", "one-biology-book"),
           ("chemistry", "one-chemistry-book"), ("earth", "one-earth-and-space-sciences-book"),
           ("quant", "one-quant-book")]
LANGUAGES = ["en", "fr", "nl", "es", "pt", "id", "hi", "ar"]
LANGUAGE_BYTES = 100_000  # of English, per subject: about 200 kB per language
CODE_BYTES = 2_000_000
HOLD_OUT_EVERY = 10
MIN_PARAGRAPH = 80
INLINE_MATH = re.compile(r"\$[^$\n]{1,40}\$")
LATEX_LEFT = re.compile(r"[\\${}_^&]")
DROP = ("tikzpicture|omfigure|figure|table|tabular|exercise|problem|equation\\*?|align\\*?|gather\\*?|multline\\*?|"
        "center|circuitikz|proof|lstlisting|minted|strategyfile|predictorcard|dated|omsources|thebibliography")


def paragraphs(tex: str) -> list[str]:
    """Strip LaTeX down to text, and return every block between blank lines, kept or not, so that editions align."""
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    tex = tex.split("\\begin{exercise}")[0]
    tex = re.sub(rf"\\begin\{{({DROP})\}}.*?\\end\{{\1\}}", "\n\n", tex, flags=re.S)
    tex = re.sub(r"\\\[.*?\\\]", "\n\n", tex, flags=re.S)
    tex = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", tex)
    tex = re.sub(r"\\(?:index|label)\{[^{}]*\}", "", tex)
    tex = re.sub(r"~?\(?\\[cC]ref\{[^{}]*\}\)?", "", tex)
    tex = re.sub(r"\\qty\{([^{}]*)\}\{([^{}]*)\}", r"\1 \2", tex)
    tex = re.sub(r"\\(?:num|ce|unit|emph|textbf|textit|texttt|SI|si|textsc)\{([^{}]*)\}", r"\1", tex)
    tex = re.sub(r"\\(?:begin|end)\{[^{}]*\}(?:\[[^\]]*\])?", "\n\n", tex)
    tex = re.sub(r"\\(?:chapter|section|subsection|paragraph)\*?\{[^{}]*\}", "\n\n", tex)
    tex = re.sub(r"\\item\b(?:\[[^\]]*\])?", " ", tex)
    for latex, plain in [("``", '"'), ("''", '"'), ("---", " - "), ("--", "-"), ("~", " "), ("\\,", " "), ("\\%", "%"),
                         ("\\&", "and")]:
        tex = tex.replace(latex, plain)
    return [" ".join(p.split()) for p in re.split(r"\n\s*\n", tex)]


def is_text(paragraph: str) -> bool:
    """Long enough, and no LaTeX left outside short inline maths."""
    return len(paragraph) >= MIN_PARAGRAPH and not LATEX_LEFT.search(INLINE_MATH.sub("", paragraph))


def chapters(repo: str, year: str = "") -> list[Path]:
    """The English chapter files of a repository, or of one year of it. Interview books are not text about the world."""
    years = [BOOKS / repo / "parts" / year] if year else sorted((BOOKS / repo / "parts").iterdir())
    return [tex for y in years if y.is_dir() and not y.name.startswith("interviews") for tex in sorted(y.glob("[0-9]*.tex"))]


def write_xz(path: Path, text: str) -> None:
    path.write_bytes(lzma.compress(text.encode("utf8"), preset=9))
    digest = hashlib.sha256(text.encode("utf8")).hexdigest()[:16]
    print(f"{path.relative_to(HERE)}: {len(text.encode('utf8')):,} bytes, {path.stat().st_size:,} as xz, sha256 {digest}")


def base_corpus() -> None:
    seen: set[str] = set()
    documents, rows = [], []
    for domain, repo in DOMAINS:
        for i, tex in enumerate(chapters(repo)):
            kept = []
            for p in paragraphs(tex.read_text(encoding="utf8")):
                if is_text(p) and p.isascii() and p not in seen:
                    seen.add(p)
                    kept.append(p)
            if not kept:
                continue
            split = "val" if i % HOLD_OUT_EVERY == HOLD_OUT_EVERY - 1 else "train"
            text = "\n\n".join(kept) + "\n\n"
            documents.append(text)
            rows.append(f"{domain}\t{domain}/{tex.parent.name}/{tex.stem}\t{split}\t{len(text)}")
    write_xz(HERE / "one_course_corpus.txt.xz", "".join(documents))
    (HERE / "one_course_corpus.index.tsv").write_text("domain\tdoc_id\tsplit\tchars\n" + "\n".join(rows) + "\n", encoding="utf8")


def aligned(tex: Path) -> list[list[str]] | None:
    """One list of kept paragraphs per language, index by index, or None if the editions disagree on the blocks."""
    editions = []
    for lang in LANGUAGES:
        path = tex if lang == "en" else tex.parent / lang / tex.name
        if not path.exists():
            return None
        editions.append(paragraphs(path.read_text(encoding="utf8")))
    if len({len(e) for e in editions}) > 1:
        return None
    rows = [row for row in zip(*editions, strict=True) if all(is_text(p) for p in row)]
    return [list(col) for col in zip(*rows, strict=True)] if rows else None


def language_samples() -> None:
    """Whole chapters, evenly spaced through the school and university years, in the same order in every language."""
    years = ["grade-10", "grade-11", "grade-12", "bachelor-1", "bachelor-2", "bachelor-3"]
    picked = []
    for repo in ["one-physics-book", "one-biology-book"]:
        candidates = [a for y in years for tex in chapters(repo, y) if (a := aligned(tex))]
        size = sum(len(p) + 2 for a in candidates for p in a[0])
        stride = max(1, size // LANGUAGE_BYTES)
        picked += candidates[::stride]
        print(f"{repo}: {len(candidates)} chapters align, {size:,} characters of English, every {stride}")
    (HERE / "languages").mkdir(exist_ok=True)
    for i, lang in enumerate(LANGUAGES):
        write_xz(HERE / "languages" / f"{lang}.txt.xz", "".join(p + "\n\n" for a in picked for p in a[i]))


def code_sample() -> None:
    """Short, ASCII Python files of the quant book, evenly spaced."""
    root = BOOKS / "one-quant-book" / "code"
    files = [f for f in sorted(root.rglob("*.py")) if "tests" not in f.parts and f.stat().st_size <= 20_000]
    files = [f for f in files if (t := f.read_bytes()).isascii() and len(t) >= 200]
    stride = max(1, sum(f.stat().st_size for f in files) // CODE_BYTES)
    write_xz(HERE / "code_sample.txt.xz", "\n\n".join(f.read_text(encoding="utf8").strip() for f in files[::stride]) + "\n")


def main() -> None:
    target = HERE / "one_course_corpus.txt.xz"
    if target.exists() and "--force" not in sys.argv:
        raise SystemExit(f"{target.name} exists and is frozen: every printed number depends on it. --force overwrites it.")
    base_corpus()
    language_samples()
    code_sample()


if __name__ == "__main__":
    main()
