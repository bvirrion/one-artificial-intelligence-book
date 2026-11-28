#!/usr/bin/env python3
"""Format rules special to this series, for one chapter: tools/check_chapter.py <slug>/<NN-chapter>

At least 10 listings in a lesson chapter and 6 in a project chapter, at least one failure box, every failure of a known
kind, as many paper files as the outline marks with six fields each in order, and interview roles from the fixed list.
Every step's listings must say what to do (new file, add, replace, delete), and name the listing a step grows from when that
is not the previous step: the first expert reader, typing from print, got stuck on exactly this.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROLES = {"research", "pretraining", "post-training", "inference", "infra", "evals", "safety", "applied"}
FIELDS = ["The problem", "The key idea", "The derivation", "What actually mattered", "What superseded it",
          "A small reproduction"]
OPERATION = re.compile(r"\b(new file|add|insert|replac\w*|delet\w*|chang\w*|in place of)\b", re.I)
OUTLINE = {"mathematics": ("foundations.md", 1), "classical-ml": ("foundations.md", 2),
           "deep-learning": ("foundations.md", 3), "reinforcement-learning": ("foundations.md", 4),
           "language-models": ("llm-training.md", 5), "pretraining": ("llm-training.md", 6),
           "hardware": ("llm-training.md", 7),
           "distributed": ("llm-training.md", 8), "post-training": ("post-training-inference-evals.md", 9),
           "inference": ("post-training-inference-evals.md", 10),
           "evaluation": ("post-training-inference-evals.md", 11), "agents": ("around-the-models.md", 16),
           "alignment": ("around-the-models.md", 17), "safeguards": ("around-the-models.md", 18),
           "industry": ("around-the-models.md", 19), "generative-images": ("beyond-text.md", 12),
           "generative-media": ("beyond-text.md", 13), "vision-robotics-science": ("beyond-text.md", 14),
           "production-ml": ("beyond-text.md", 15)}
# The interview books (interviews-1..3) have no lessons and are checked by tools/check_interview_book.py.


def outline_papers(slug: str, number: int) -> int | None:
    fname, book = OUTLINE[slug]
    text = (ROOT / "outline" / fname).read_text(encoding="utf8")
    start = text.index(f"## One Artificial Intelligence Book {book} ")
    end = text.find("\n## ", start + 10)
    m = re.search(rf"^{number}\. \*\*.*$", text[start:end if end > 0 else None], re.M)
    if not m:
        return None
    k = re.search(r"\[(\d+)\]\s*$", m.group(0))
    return int(k.group(1)) if k else 0


def balanced(text: str, start: int) -> tuple[str, int]:
    """The group opening at text[start] == '{', and the index just after it."""
    depth = 0
    for i in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return text[start + 1 : i], i + 1
    raise ValueError("unbalanced group")


def step_captions(src: str) -> dict[str, list[str]]:
    """Captions of the listings of each step file, in the order of the chapter."""
    found: dict[str, list[str]] = {}
    for m in re.finditer(r"\\(omcodes?)(?=\{)", src):
        groups, at = [], m.end()
        for _ in range(3 if m.group(1) == "omcodes" else 4):
            group, at = balanced(src, at)
            groups.append(group)
        if "/steps/" in groups[0]:
            found.setdefault(groups[0].rsplit("/", 1)[1], []).append(groups[-1])
    return found


def check_instructions(ch: str, src: str) -> list[str]:
    bad = []
    steps = ROOT / "code" / ch / "steps"
    if not steps.exists():
        return bad
    parents = {}
    sequence = steps / "SEQUENCE.txt"
    if sequence.exists():
        for line in sequence.read_text(encoding="utf8").splitlines():
            m = re.match(r"(\S+) <- (\S+)", line)
            if m:
                parents[m.group(1)] = m.group(2)
    names = sorted(p.name for p in steps.glob("s[0-9]*.*") if p.suffix in (".py", ".sh", ".cpp", ".rs", ".cu"))
    captions = step_captions(src)
    for i, name in enumerate(names):
        text = " ".join(captions.get(name, []))
        if name in captions and not OPERATION.search(text):
            bad.append(f"{name}: no caption says what to do (new file, add, replace, delete)")
        parent = parents.get(name)
        if parent and parent != "new" and i and parent != names[i - 1] and name in captions and "\\cref{lst:" not in text:
            bad.append(f"{name}: grows from {parent}, not the previous step, and no caption names the listing")
    return bad


def main() -> int:
    ch = sys.argv[1]
    slug, name = ch.split("/")
    src = (ROOT / "parts" / f"{ch}.tex").read_text(encoding="utf8")
    bad = []
    project = "-project-" in f"-{name}"
    listings = len(re.findall(r"\\omcodes?\{", src))
    outputs = len(re.findall(r"\\omoutput(?:\[[^\]]*\])?\{", src))
    # Book 19 (The Industry) is a reference book: its own floor (sync, 2026-11-13).
    floor = (6 if project else 4) if slug == "industry" else (6 if project else 10)
    if listings < floor:
        bad.append(f"{listings} listings (want at least {floor})")
    if outputs < 1:
        bad.append("no captured output")
    kinds = re.findall(r"\\begin\{failure\}\{([^}]*)\}", src)
    if not kinds:
        bad.append("no failure box")
    for k in kinds:
        if k not in ("crashes", "hangs", "nolearn", "wrong"):
            bad.append(f"unknown failure kind {k}")
    want = outline_papers(slug, int(name[:2]))
    papers = re.findall(r"\\begin\{paperfile\}.*?\\end\{paperfile\}", src, re.S)
    if want is not None and len(papers) != want:
        bad.append(f"{len(papers)} paper files, the outline marks {want}")
    for p in papers:
        if re.findall(r"\\sfield\{([^}]*)\}", p) != FIELDS:
            bad.append("a paper file does not have the six fields in order")
    for roles in re.findall(r"\\iqroles\{([^}]*)\}", src):
        for r in roles.split(","):
            if r.strip() not in ROLES:
                bad.append(f"unknown interview role '{r.strip()}'")
    bad += check_instructions(ch, src)
    for b in bad:
        print(f"  FAIL: {b}")
    print(f"  format: {listings} listings, {outputs} outputs, {len(kinds)} failures, {len(papers)} paper files")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
