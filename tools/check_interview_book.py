#!/usr/bin/env python3
"""The gate for the interview books, Books 20-22 (sources/INTERVIEW_BOOKS.md). Exit 1 on any failure.

Usage:
  .venv/bin/python tools/check_interview_book.py interviews-1          while writing: lists chapters not yet written
  .venv/bin/python tools/check_interview_book.py interviews-1 --final  closing: every outline chapter, exact counts
  .venv/bin/python tools/check_interview_book.py interviews-1 --neighbours 18-attention
                                       the lesson books' interview questions nearest each question of a chapter
  .venv/bin/python tools/check_interview_book.py --lesson-iq B3.19 B5.7-9
                                       the lesson books' interview questions a chapter must keep clear of
  .venv/bin/python tools/check_interview_book.py --cross               no shared stem wording across the three books

Ported from ../one-quant-book/tools/check_interview_book.py by Book 20's writer (Phase A, 2026-11-14), and adapted to
this series: its roles and employer types, its prefixes and entry files, and an originality test against this series'
own books. Checks every chapter listed in parts/<slug>/part.tex against its answers, tests and ledger, then the
book-wide rules, the originality test, then the build log. A chapter whose file is still the skeleton make_briefs.py
wrote (a title and a TODO) is listed as not written yet, and fails only with --final.

Originality (run every time, so per chapter as it is written):
  1. no run of eight words shared between a question or answer of this book and any text of the lesson books
     (every chapter and solution file of parts/<slug>/ outside the interview books, whole, not only their boxes),
     nor the question and evidence fields of the local harvest (sources/interview-harvest/*.jsonl, not in git);
  2. no stem too close in content to an `interviewq` box of the lesson books: those stems are short, so eight words
     rarely run. A cosine over content words (tf-idf) at or above NEAR_FAIL fails, unless the chapter's ledger
     carries a line `- near-ok iq:<ours> iq:<theirs>: <how the question differs>`; at or above NEAR_SHOW it is printed
     for a human to read;
  3. no two stems of this book share an eight-word run (a timed test must not repeat a topic chapter's question).
"""
import collections
import hashlib
import json
import math
import pathlib
import re
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
BOOKS = {
    "interviews-1": ("iv1", "one_ai_book_20_interviews_1"),
    "interviews-2": ("iv2", "one_ai_book_21_interviews_2"),
    "interviews-3": ("iv3", "one_ai_book_22_interviews_3"),
}
# Median answer length (words) below which a chapter fails, per book. Book 20 aims at about 170; the code book at
# about 220 (as in the quant series' code book).
CHAPTER_MEDIAN_FLOOR = {"interviews-1": 130, "interviews-2": 130, "interviews-3": 170}
BOOK_MEDIAN_FLOOR = 140
BOOK = ""
PREFIX = ""
PARTS = ROOT
FINAL = False
TEST_CHAPTERS = ("timed-test",)
MAX_LISTING_LINE = 94
ROLES = {"research", "pretraining", "post-training", "inference", "infra", "evals", "safety", "applied", "DS", "MLE"}
FIRMS = {"frontier lab", "big tech", "applied AI", "data team", "any"}
LEVELS = {"junior", "experienced"}
BANNED_ENVS = ("definition", "theorem", "proposition", "lemma", "corollary", "method", "example", "notation",
               "remark", "exercise", "problem", "interviewq", "lstlisting", "tutorial", "build", "paperfile",
               "failure")
BANNED_STEM = re.compile(
    r"\b(this|the|previous|next|earlier|last) (chapter|section|book)\b|\b(previous|next|last|earlier|preceding) "
    r"question\b|\bas above\b|\bsee question\b|\bBook~?\s?\d|\\ref\{", re.I)
# Words that must never print, kept as one-way hashes so that this file doesn't spell them out (from the quant series).
ALWAYS_BANNED_HASHES = {
    "cf12f8f5bc9976971df6a9a5a3eec4289aab466636cb7f7fc8dce1626b3660f6",
    "c574a172dfa4eef63c8ad3a297807e6e9c7d1556f37daca3b5807b938044533d",
    "b39f4d657623ab79ce38f7b5c5c16b749fe9d65c64c7500290f8d4b5653d5f39",
    "a8cbec35401b68f84e07fb7a1748be3028fa2914653831e26e08e0202d905cd8",
    "8ee9938e4b960a50540f1ca9299facc5a5f342d0848b402c322fd14592e4bc32",
    "427c508339ac90f63ee04e94059593ba9a35ae4ee7c099dbb3c15e6cd79736c0",
}
SHINGLE = 8
NEAR_SHOW = 0.45
NEAR_FAIL = 0.60
EXEMPT = ["one artificial intelligence book", "why it matters", "classic wrong answer"]
HARVEST = ROOT / "sources" / "interview-harvest"


def banned_words(text):
    """Return the words of text whose lower-case form hashes to a banned word."""
    words_seen = set(re.findall(r"[A-Za-z]+", text))
    return sorted(w for w in words_seen if hashlib.sha256(w.lower().encode()).hexdigest() in ALWAYS_BANNED_HASHES)


Q = re.compile(
    r"\\begin\{question\}(\[(?:[^\[\]]|\[[^\]]*\])*\])?\s*\\label\{(iq:iv\d:[^}]+)\}(.*?)\\end\{question\}", re.S
)
A = re.compile(r"\\begin\{solution\}\{([^}]+)\}(.*?)\\end\{solution\}", re.S)
LESSON_IQ = re.compile(
    r"\\begin\{interviewq\}(?:\[(?:[^\[\]]|\[[^\]]*\])*\])?\s*\\label\{([^}]+)\}(.*?)\\end\{interviewq\}", re.S)

fails = []


def bad(where, what):
    fails.append(f"{where}: {what}")


def words(tex):
    tex = re.sub(r"(?<!\\)%.*", " ", tex)
    tex = re.sub(r"\\(?:index|label|omcode|cref|Cref|ref|pageref)\*?(?:\{[^{}]*\})+", " ", tex)
    tex = re.sub(r"\\\[.*?\\\]|\$[^$]*\$", " x ", tex, flags=re.S)
    tex = re.sub(r"\\[a-zA-Z]+\*?", " ", tex)
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", tex))


def tags(opt):
    out = {}
    out["stars"] = opt.count(r"\star")
    for name in ("iqroles", "iqfirm", "iqlevel"):
        m = re.search(r"\\" + name + r"\{([^}]*)\}", opt)
        out[name] = [x.strip() for x in m.group(1).split(",")] if m else None
    return out


def outline():
    rows, here = {}, False
    for line in (ROOT / "outline" / "interviews.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            here = line[3:].split()[0] == BOOK
        m = re.match(r"\|\s*(\d+)\s*\|\s*([a-z0-9-]+)\s*\|\s*(\d+)\s*\|", line)
        if here and m:
            rows[f"{int(m.group(1)):02d}-{m.group(2)}"] = int(m.group(3))
    return rows


def is_skeleton(tex):
    """True for a chapter file that is still what make_briefs.py wrote: a title, a label and a TODO."""
    rest = re.sub(r"\\chapter\{[^}]*\}\\label\{[^}]*\}", "", tex)
    rest = re.sub(r"(?<!\\)%.*", "", rest)
    return not rest.strip()


# ---------------------------------------------------------------------------------------------------- originality
DROP = re.compile(
    r"\\(?:label|ref|cref|Cref|eqref|pageref|index|iqroles|iqfirm|iqlevel|omcode|omcodes|omoutput|includegraphics"
    r"|input|ominput|ominputsol|pgfplotstableread|addplot|url|href|hyperref)\*?"
    r"(?:\[[^\]]*\])?\{[^{}]*\}(?:\{[^{}]*\})*")
TOKEN = re.compile(r"[a-z]+|\d+(?:\.\d+)?")
STOP = set("""a an and are as at be been being but by can do does for from had has have how if in into is it its
of on or so such than that the their them then there these they this to was we were what when where which while who
why will with would you your one two each any all not no more most other some same only also very much many may
should could must our out over under up down about after before between both few further here just own too""".split())


def tokens(tex):
    tex = re.sub(r"(?<!\\)%.*", " ", tex)
    tex = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", tex)
    tex = re.sub(r"^\{[^{}]*\}|^\[(?:[^\[\]]|\[[^\]]*\])*\]", " ", tex.lstrip())
    tex = DROP.sub(" ", tex)
    tex = re.sub(r"\\(sqrt|log|exp|max|min|sum|prod|det|frac)(?![a-zA-Z])", r" \1 ", tex)  # keep math's words
    tex = re.sub(r"\\[a-zA-Z]+\*?", " ", tex)
    return TOKEN.findall(tex.lower())


def shingles(toks):
    out = set()
    for i in range(len(toks) - SHINGLE + 1):
        sh = tuple(toks[i : i + SHINGLE])
        if sum(w.isalpha() and len(w) > 2 for w in sh) < 5:  # formula-only or number-only runs are not wording
            continue
        if not any(e in " ".join(sh) for e in EXEMPT):
            out.add(sh)
    return out


def content(toks):
    return [w[:-1] if len(w) > 4 and w.endswith("s") else w for w in toks if w.isalpha() and w not in STOP]


def lesson_books():
    return sorted(p for p in (ROOT / "parts").iterdir() if p.is_dir() and not p.name.startswith("interviews"))


# Sibling interview books a book must also keep clear of (2026-11-27, reported by Books 21 and 22's writers): each
# book is checked against the EARLIER ones only, so that a closed book's gate never turns red because of a later book.
# One Quant Book 20 (code interviews) is the closest sibling of Book 22. Its labels share the iv3 prefix with Book 22's,
# so they are read as iq:quant-iv3:..., which is also how a near-ok line names them.
QUANT_CODE = ROOT.parent / "one-quant-book" / "parts" / "interviews-3"
SIBLINGS = {
    "interviews-1": [],
    "interviews-2": [(ROOT / "parts" / "interviews-1", "")],
    "interviews-3": [(ROOT / "parts" / "interviews-1", ""), (ROOT / "parts" / "interviews-2", ""),
                     (QUANT_CODE, "quant-")],
}


def sibling_files(book):
    """(file, label prefix): the English question and answer files of the sibling interview books (no translations)."""
    for parts, pfx in SIBLINGS.get(book, []):
        if not parts.exists():
            continue
        for f in sorted(list(parts.glob("[0-9]*.tex")) + list((parts / "solutions").glob("[0-9]*.tex"))):
            yield f, pfx


def our_texts(book):
    """(where, kind, text): every question stem and answer of the book, and its text chapters whole."""
    parts = ROOT / "parts" / book
    for f in sorted(parts.rglob("[0-9]*.tex")):
        body = f.read_text(encoding="utf-8")
        found = False
        for m in Q.finditer(body):
            found = True
            yield m.group(2), "stem", m.group(3)
        for m in A.finditer(body):
            found = True
            yield f"answer to {m.group(1)}", "answer", m.group(2)
        if not found and f.parent == parts and not is_skeleton(body):
            yield str(f.relative_to(ROOT)), "text", body


def near_ok(book):
    ok = set()
    for led in (ROOT / "sources" / book).glob("[0-9]*.md"):
        for m in re.finditer(r"^- near-ok (iq:\S+) (iq:\S+):\s*\S", led.read_text(encoding="utf-8"), re.M):
            ok.add((m.group(1), m.group(2)))
    return ok


def shared(toks, ours):
    """The runs of toks that are keys of ours (ours is already filtered, so theirs need not be)."""
    return {tuple(toks[i : i + SHINGLE]) for i in range(len(toks) - SHINGLE + 1)} & ours.keys()


def nearest(mine, lesson_stems, top=3):
    """For each of our stems, the lesson interviewq stems closest in content: {label: [(cosine, their label)]}."""
    docs = {k: collections.Counter(content(v)) for k, v in lesson_stems.items()}
    ours = {k: collections.Counter(content(v)) for k, v in mine.items()}
    df = collections.Counter()
    for c in list(docs.values()) + list(ours.values()):
        df.update(c.keys())
    n_docs = len(docs) + len(ours)

    def vec(c):
        v = {w: (1 + math.log(n)) * math.log((1 + n_docs) / (1 + df[w])) for w, n in c.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / norm for w, x in v.items()}

    theirs = {k: vec(c) for k, c in docs.items()}
    index = collections.defaultdict(list)
    for k, v in theirs.items():
        for w in v:
            index[w].append(k)
    out = {}
    for k, c in ours.items():
        v = vec(c)
        cand = {t for w in v for t in index.get(w, ())}
        out[k] = sorted(((sum(x * theirs[t].get(w, 0.0) for w, x in v.items()), t) for t in cand), reverse=True)[:top]
    return out


def originality(book, verbose=True, only=None):
    """Return (hits, counts, near). hits are failures; counts say how much the test saw, so that it cannot pass on
    nothing; near maps each of our stems to its closest lesson interviewq stems."""
    ours, stems = {}, {}
    n_ours = 0
    for where, kind, text in our_texts(book):
        n_ours += 1
        toks = tokens(text)
        for sh in shingles(toks):
            ours.setdefault(sh, where)
        if kind == "stem":
            stems[where] = toks
    hits = []
    # 1a. against every lesson chapter and solution file, whole
    n_files = 0
    lesson_stems = {}
    for lb in lesson_books():
        for f in sorted(lb.rglob("*.tex")):
            if f.name in ("part.tex", "solutions.tex"):
                continue
            n_files += 1
            text = f.read_text(encoding="utf-8")
            for sh in shared(tokens(text), ours):
                hits.append(f"{ours[sh]} shares with {f.relative_to(ROOT)}: {' '.join(sh)}")
            for m in LESSON_IQ.finditer(text):
                lesson_stems[m.group(1)] = tokens(m.group(2))
    # 1c. against the sibling interview books, whole, and their stems for the content test below
    n_sib = 0
    for f, pfx in sibling_files(book):
        n_sib += 1
        text = f.read_text(encoding="utf-8")
        where = f.relative_to(ROOT.parent)
        for sh in shared(tokens(text), ours):
            hits.append(f"{ours[sh]} shares with {where}: {' '.join(sh)}")
        for m in Q.finditer(text):
            lesson_stems[m.group(2).replace("iq:", "iq:" + pfx, 1)] = tokens(m.group(3))
    # 1b. against the local harvest (optional: absent on CI)
    n_rows, near_titles = 0, []
    our_joined = {w: " ".join(t) for w, t in stems.items()}
    for path in sorted(HARVEST.glob("*.jsonl")) if HARVEST.exists() else []:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            n_rows += 1
            for field in ("question", "evidence"):
                toks = TOKEN.findall(str(row.get(field, "")).lower())
                for sh in shared(toks, ours):
                    hits.append(f"{ours[sh]} shares with harvest {row.get('source_site')}: {' '.join(sh)}")
                if field == "question" and 5 <= len(toks) < SHINGLE:
                    title = " ".join(toks)
                    near_titles += [f"{w}: {title}" for w, j in our_joined.items() if title in j]
    # 2. stems against the lesson books' interviewq stems, by content
    allowed = near_ok(book)
    near = nearest({k: v for k, v in stems.items() if only is None or only in k}, lesson_stems)
    shown = []
    for k, scored in near.items():
        for score, t in scored:
            if score >= NEAR_FAIL and (k, t) not in allowed:
                hits.append(f"{k} is close to {t} (cosine {score:.2f}): ask something else, or log a near-ok line")
            elif score >= NEAR_SHOW:
                shown.append(f"{k} ~ {t} ({score:.2f})")
    # 3. no two stems of this book share eight words
    seen = {}
    for k, toks in stems.items():
        for sh in shingles(toks):
            other = seen.setdefault(sh, k)
            if other != k:
                hits.append(f"{other} and {k} share a stem run: {' '.join(sh)}")
    counts = dict(ours=n_ours, shingles=len(ours), lesson_files=n_files, lesson_iq=len(lesson_stems),
                  harvest_rows=n_rows, sibling_files=n_sib)
    if verbose:
        print(f"originality: {n_ours} texts of ours, {len(ours)} shingles, against {n_files} lesson files, "
              f"{n_sib} sibling interview files, {len(lesson_stems)} interviewq and sibling stems and {n_rows} "
              f"harvest rows")
        for line in sorted(set(near_titles))[:40]:
            print("  near a short harvest title (read it):", line)
        for line in shown[:60]:
            print("  near a lesson interview question (read it):", line)
    return hits, counts, near


def neighbours(book, chapter):
    """Print the three lesson interviewq stems nearest each question of one chapter (a writing aid)."""
    slug = chapter.split("-", 1)[1] if chapter[:2].isdigit() else chapter
    hits, _, near = originality(book, verbose=False, only=f":{slug}:")
    for k in sorted(near, key=lambda x: int(x.rsplit(":", 1)[1])):
        print(k)
        for score, t in near[k]:
            print(f"   {score:.2f}  {t}")
    for h in hits:
        print("  HIT", h)


def lesson_iq(specs):
    """Print the interviewq stems of lesson chapters given as B3.19 or B5.7-9: what a chapter must keep clear of."""
    sys.path.insert(0, str(ROOT / "tools"))
    from termlink import books  # noqa: E402  (the entry files say which slug a book number has)

    for spec in specs:
        m = re.fullmatch(r"B(\d+)\.(\d+)(?:-(\d+))?", spec)
        if not m:
            sys.exit(f"not a chapter spec: {spec} (write B3.19 or B5.7-9)")
        book, first = int(m.group(1)), int(m.group(2))
        last = int(m.group(3) or first)
        slug = books.years(book)[0]
        for f in sorted((ROOT / "parts" / slug).glob("[0-9]*.tex")):
            if first <= int(f.name[:2]) <= last:
                for x in LESSON_IQ.finditer(f.read_text(encoding="utf-8")):
                    text = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", x.group(2))
                    print(f"{x.group(1)}: {' '.join(text.split())}")


# ---------------------------------------------------------------------------------------------------- the chapter
def check_listings(stem, tex):
    for path, first, last in re.findall(r"\\omcode\{([^}]+)\}\{(\d+)\}\{(\d+)\}", tex):
        try:
            lines = (ROOT / path).read_text(encoding="utf-8").splitlines()[int(first) - 1 : int(last)]
        except OSError:
            continue  # tools/check_omcode.py reports a missing file
        for i, line in enumerate(lines, int(first)):
            if len(line) > MAX_LISTING_LINE:
                bad(stem, f"{path}:{i} is {len(line)} characters (a printed line is at most {MAX_LISTING_LINE})")


def check_prose_code(stem, tex):
    for m in re.finditer(r"\\texttt\{([^{}]*)\}", tex):
        if ">>" in m.group(1) or "<<" in m.group(1) or "'" in m.group(1):
            bad(stem, f"\\texttt with >>, << or a straight apostrophe prints wrongly: {m.group(0)[:50]}")


def check_log():
    log = ROOT / "build" / f"{BOOKS[BOOK][1]}.log"
    if not log.exists():
        bad(BOOK, f"no build log {log.name}: build the book first")
        return
    text = log.read_text(encoding="latin-1")
    e = len(re.findall(r"^!", text, re.M))
    u = len(re.findall(r"undefined", text, re.I))
    o = text.count("Overfull")
    print(f"log: errors {e} / undefined {u} / overfull {o}")
    if (e, u, o) != (0, 0, 0):
        bad(BOOK, f"build log has {e} errors, {u} undefined, {o} overfull")


def forbidden_names():
    names = []
    for line in (ROOT / "tools" / "firm_names.txt").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            names.append(line.strip())
    return names


def check_ledger(stem, text, firm_names):
    """The chapter's ledger: dated boxes cited, rows complete, named firms sourced, or an explicit 'no facts'."""
    ledger = ROOT / "sources" / BOOK / f"{stem}.md"
    if not ledger.exists():
        bad(stem, "no ledger file")
        return
    led = ledger.read_text(encoding="utf-8")
    rows = [r for r in led.splitlines() if re.match(r"\|\s*F\d+", r)]
    for r in rows:
        if not re.search(r"https?://", r):
            bad(stem, f"ledger row without a URL: {r[:40]}")
        if not re.search(r"20\d\d-[01]\d-[0-3]\d", r):
            bad(stem, f"ledger row without an access date: {r[:40]}")
    if not rows and "**No external facts.**" not in led:
        bad(stem, "the ledger has no fact rows and does not say **No external facts.**")
    nb, labels = text.count("\\begin{dated}"), re.findall(r"\\label\{(dat:[^}]*)\}", text)
    if nb != len(labels):
        bad(stem, f"{nb} dated boxes but {len(labels)} dat: labels")
    for d in labels:
        if d not in led:
            bad(stem, f"dated box {d} has no ledger row")
    for name in firm_names:
        if re.search(r"\b" + re.escape(name) + r"\b", text) and name not in led:
            bad(stem, f"firm name {name} without a ledger row")


def check_common(stem, text):
    if '"' in re.sub(r"(?<!\\)%.*", "", text):
        bad(stem, "straight quote")
    if text.count("``") != text.count("''"):
        bad(stem, f"quote balance {text.count('``')} open, {text.count(chr(39) * 2)} close")
    for line in text.splitlines():
        if "..." in line and "\\dots" not in line and "\\foreach" not in line:
            bad(stem, f"drafty dots: {line.strip()[:60]}")
    if re.search(r"end\{[a-z]*>", text):
        bad(stem, "\\end{...> typo")
    if "\\omterm" in text:
        bad(stem, "\\omterm: this book has no term links")
    if re.search(r"\\emph\{[^}]*\}\s*\\index\{", text):
        bad(stem, "\\emph + \\index marks a definition, and this book defines nothing: use a plain \\index")
    if re.search(r"\\(?:new|renew|provide)command|\\usepackage", text):
        bad(stem, "chapter files define no macros")
    for env in BANNED_ENVS:
        if f"\\begin{{{env}}}" in text:
            bad(stem, f"environment {env} is not used in this book")
    for name in banned_words(text):
        bad(stem, f"banned name {name}")


def check_chapter(stem, expected, firm_names):
    ch, sol = PARTS / f"{stem}.tex", PARTS / "solutions" / f"{stem}.tex"
    slug = stem.split("-", 1)[1]
    is_test = slug.startswith(TEST_CHAPTERS)
    if not ch.exists():
        bad(stem, "missing chapter file")
        return None
    body = ch.read_text(encoding="utf-8")
    if f"\\label{{ch:{PREFIX}:{slug}}}" not in body:
        bad(stem, "chapter label missing")
    if is_skeleton(body):
        if FINAL:
            bad(stem, "not written")
        else:
            print(f"  TODO {stem}: not written yet")
        return None
    if expected == 0:  # a chapter of text with no questions, such as how to train
        if sol.exists():
            bad(stem, "a chapter with no questions has no answers file")
        if "\\begin{question}" in body:
            bad(stem, "the outline gives this chapter no questions")
        check_common(stem, body)
        check_ledger(stem, body, firm_names)
        print(f"{stem:<44} text chapter, {words(body)} words")
        return []
    if not sol.exists():
        bad(stem, "missing solutions file")
        return None
    answers = sol.read_text(encoding="utf-8")
    if not is_test and "\\begin{ivtrains}" not in body:
        bad(stem, "no ivtrains block")
    if not answers.lstrip().startswith(f"\\section*{{Chapter \\ref{{ch:{PREFIX}:{slug}}}"):
        bad(stem, "solutions file does not open with the chapter heading")

    questions = list(Q.finditer(body))
    labels = [m.group(2) for m in questions]
    if body.count("\\begin{question}") != len(questions):
        bad(stem, "a question has no label directly after its options")
    if expected is not None and len(questions) != expected:
        if FINAL or len(questions) > expected:
            bad(stem, f"{len(questions)} questions, the outline says {expected}")
        else:
            print(f"  TODO {stem}: {len(questions)} of {expected} questions so far")
    want = [f"iq:{PREFIX}:{slug}:{i}" for i in range(1, len(labels) + 1)]
    if labels != want:
        bad(stem, f"labels are not 1..n in order: {[a for a, b in zip(labels, want, strict=True) if a != b][:4]}")

    last_stars = 0
    for m in questions:
        label, stem_text = m.group(2), m.group(3)
        opt = m.group(1) or ""
        t = tags(opt)
        if is_test:
            if any(t[k] for k in ("iqroles", "iqfirm", "iqlevel")) or t["stars"]:
                bad(label, "a timed test carries no stars or tags")
        else:
            if not 1 <= t["stars"] <= 4:
                bad(label, f"{t['stars']} stars")
            if t["stars"] < last_stars:
                bad(label, "stars go down: order by non-decreasing stars")
            last_stars = t["stars"]
            if "any" in (t["iqfirm"] or []) and len(t["iqfirm"]) > 1:
                bad(label, "employer tag 'any' stands alone")
            for key, vocab in (("iqroles", ROLES), ("iqfirm", FIRMS), ("iqlevel", LEVELS)):
                if not t[key]:
                    bad(label, f"no \\{key}")
                elif set(t[key]) - vocab:
                    bad(label, f"\\{key} has {sorted(set(t[key]) - vocab)}")
        if BANNED_STEM.search(stem_text):
            bad(label, f"refers to other text: {BANNED_STEM.search(stem_text).group(0)!r}")
        for cref in re.findall(r"\\[cC]ref\{([^}]*)\}", stem_text):
            if not cref.startswith(("lst:", "fig:")):
                bad(label, f"a stem may only \\cref a listing or a figure, not {cref}")
        if words(stem_text) < 8:
            bad(label, "stem under 8 words: is it complete?")

    found = list(A.finditer(answers))
    answer_labels = [m.group(1) for m in found]
    if answer_labels != labels:
        bad(stem, "answers do not match the questions, in order")
    by_stars = {}
    counts = []
    star_of = {m.group(2): tags(m.group(1) or "")["stars"] for m in questions}
    for m in found:
        n = words(m.group(2))
        counts.append(n)
        stars = star_of.get(m.group(1), 0)
        by_stars.setdefault(stars, []).append(n)
        if "\\iqlookfor" in m.group(2):
            bad(m.group(1), "\\iqlookfor is not used here")
        if stars == 1 and n < 25:
            bad(m.group(1), f"answer has {n} words (a one-star minimum is 25)")
        if stars >= 3 and n < 100:
            bad(m.group(1), f"answer has {n} words (three stars and up need 100)")
        if stars == 0 and n < 60:
            bad(m.group(1), f"timed-test answer has {n} words (minimum 60)")

    both = body + answers
    check_common(stem, both)
    check_listings(stem, both)
    check_prose_code(stem, both)
    check_ledger(stem, both, firm_names)

    test = ROOT / "code" / BOOK / stem / "tests" / "test_solutions.py"
    if not test.exists():
        bad(stem, f"no {test.relative_to(ROOT)}")
    else:
        src = test.read_text(encoding="utf-8")
        tested = {int(x) for x in re.findall(r"def test_q(\d+)\b", src)}
        m = re.search(r"NONNUMERIC\s*=\s*\{(.*?)\n?\}", src, re.S)
        exempt = {int(x) for x in re.findall(r"(\d+)\s*:", m.group(1))} if m else set()
        for i in range(1, len(labels) + 1):
            if i not in tested | exempt:
                bad(f"iq:{PREFIX}:{slug}:{i}", "neither a test_q nor in NONNUMERIC")
        if tested & exempt:
            bad(stem, f"both tested and NONNUMERIC: {sorted(tested & exempt)}")

    dist = "/".join(str(len(by_stars.get(s, []))) for s in (1, 2, 3, 4))
    med = statistics.median(counts) if counts else 0
    floor = CHAPTER_MEDIAN_FLOOR[BOOK]
    if not is_test and len(counts) >= 15 and med < floor:
        bad(stem, f"median answer {med:.0f} words (floor {floor})")
    figures = body.count("begin{omfigure}") + answers.count("begin{omfigure}")
    print(f"{stem:<44} q {len(questions):>3}  stars {dist:<11} answer words: median {med:>5.0f}, "
          f"min {min(counts, default=0):>3}, max {max(counts, default=0):>4}  figures {figures}")
    return counts


def cross():
    """No two of the three books share eight words running in a question stem."""
    seen, hits, total = {}, [], 0
    for book in BOOKS:
        if not (ROOT / "parts" / book).exists():
            continue
        for f in sorted((ROOT / "parts" / book).glob("[0-9]*.tex")):
            for m in Q.finditer(f.read_text(encoding="utf-8")):
                total += 1
                for sh in shingles(tokens(m.group(3))):
                    where = seen.setdefault(sh, (book, m.group(2)))
                    if where[0] != book:
                        hits.append(f"{where[1]} and {m.group(2)}: {' '.join(sh)}")
    print(f"cross-book: {total} stems")
    for hit in hits[:40]:
        print("  SHARED", hit)
    print(f"CROSS-BOOK: {'GREEN' if not hits else f'RED ({len(hits)})'}")
    sys.exit(1 if hits else 0)


def main():
    global BOOK, PREFIX, PARTS, FINAL
    if "--cross" in sys.argv:
        cross()
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--lesson-iq" in sys.argv:
        lesson_iq(args)
        return
    if "--neighbours" in sys.argv and len(args) == 2 and args[0] in BOOKS:
        neighbours(args[0], args[1])
        return
    if len(args) != 1 or args[0] not in BOOKS:
        sys.exit(__doc__)
    BOOK, PREFIX, FINAL = args[0], BOOKS[args[0]][0], "--final" in sys.argv
    PARTS = ROOT / "parts" / BOOK
    part = (PARTS / "part.tex").read_text(encoding="utf-8")
    stems = re.findall(r"\\ominput\{[^}]+\}\{([^}]+)\}", part)
    sol_index = (PARTS / "solutions" / "solutions.tex").read_text(encoding="utf-8")
    sols = re.findall(r"\\ominputsol\{[^}]+\}\{([^}]+)\}", sol_index)
    plan = outline()
    if [s for s in stems if plan.get(s) != 0] != sols:
        bad("part.tex", "chapter list differs from solutions.tex (a chapter with no questions has no answers)")
    firm_names = forbidden_names()
    all_counts = []
    for stem in stems:
        if stem not in plan:
            bad(stem, "not in outline/interviews.md")
        counts = check_chapter(stem, plan.get(stem), firm_names)
        all_counts += counts or []
    missing = [s for s in plan if s not in stems]
    if missing:
        print(f"not listed in part.tex: {len(missing)} chapters")
        if FINAL:
            bad(BOOK, f"chapters missing: {missing[:6]}")
    if stems != sorted(stems):
        bad("part.tex", "chapters are not in the outline's number order")
    labels = re.findall(r"\\label\{([^}]*)\}", "".join(
        p.read_text(encoding="utf-8") for p in PARTS.rglob("*.tex") if p.name != "tracks.tex"))
    dups = {x for x in labels if labels.count(x) > 1}
    if dups:
        bad("book", f"duplicate labels {sorted(dups)[:5]}")
    if all_counts:
        print(f"book: {len(all_counts)} answers, median {statistics.median(all_counts):.0f} words")
        if len(all_counts) >= 20 and statistics.median(all_counts) < BOOK_MEDIAN_FLOOR:
            bad("book", f"median answer {statistics.median(all_counts):.0f} words (floor {BOOK_MEDIAN_FLOOR})")
    if not stems:
        bad("book", "no chapters listed")
    hits, counts, _ = originality(BOOK)
    if counts["lesson_files"] < 300 or counts["lesson_iq"] < 1000:
        bad("originality", f"saw only {counts['lesson_files']} lesson files and {counts['lesson_iq']} interviewq "
            "stems: it cannot have passed")
    if HARVEST.exists() and counts["harvest_rows"] == 0:
        bad("originality", "the harvest directory exists but holds no rows")
    for h in hits:
        bad("originality", h)
    check_log()
    for line in fails:
        print("  FAIL", line)
    print("INTERVIEW GATE: " + ("GREEN" if not fails else f"RED ({len(fails)})"))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
