"""Book 4 -- en. Curation only; the rules live in tools/termlink/.

STOP keeps a term linkable in its own chapter and nowhere else; DROP removes it everywhere.
  python3 tools/link_defined_terms.py --book 4 --unwrap --apply
  python3 tools/link_defined_terms.py --book 4 --apply
"""
AMBIG_POLICY = "drop"
# Everyday words that this book defines in a narrow sense: linking every use would be noise. Curate in Phase C.
STOP = {"agent", "environment", "policy", "episode", "trajectory", "baseline", "actor", "critic", "option", "curiosity",
        "contraction", "exploration", "exploitation", "bootstrapping", "playout"}
DROP = set()
NO_CAPITAL = set()
EXTRA = {}
EXTRA_PROTECT = [
    # code identifiers, listing and output paths are never linked
    r"\\texttt\{(?:[^{}]|\{[^{}]*\})*\}",
    r"\\om(?:codes?|output)\{[^{}]*\}",
    # no term links in box titles (rule, 2026-11-06): failure and dated titles are the second argument,
    # paper-file titles the first, weekend-problem titles the braced optional argument
    r"\\begin\{(?:failure|dated)\}\{[^{}]*\}\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}",
    r"\\begin\{paperfile\}\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}",
    r"\\begin\{problem\}\[\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}\]",
    # observed 2026-11-06: a stop-listed term capitalised at the start of a sentence was still linked outside
    # its own chapter (Exploration, in chs. 16, 21, 23); masked here
    r"\bExploration\b",
    # nor a source's title
    r"\\begin\{omsources\}.*?\\end\{omsources\}",
]
