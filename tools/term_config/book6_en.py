"""Book 6 -- en. Curation only; the rules live in tools/termlink/.

STOP keeps a term linkable in its own chapter and nowhere else; DROP removes it everywhere.
  python3 tools/link_defined_terms.py --book 6 --unwrap --apply
  python3 tools/link_defined_terms.py --book 6 --apply
"""
AMBIG_POLICY = "drop"
STOP = set()
DROP = set()
NO_CAPITAL = set()
EXTRA = {}
EXTRA_PROTECT = [
    r"\\texttt\{(?:[^{}]|\{[^{}]*\})*\}",  # tools/termlink/protect.py did not protect \texttt (Book 1 trap)
    # no term links in box titles (coordinator rule): failure and dated titles are the second argument,
    # paper-file titles the first, problem titles the braced optional one; nor in a source's title or a file path
    r"\\begin\{(?:failure|dated)\}\{[^{}]*\}\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}",
    r"\\begin\{paperfile\}\{(?:[^{}]|\{[^{}]*\})*\}",
    r"\\begin\{problem\}\[\{(?:[^{}]|\{[^{}]*\})*\}\]",
    r"\\begin\{omsources\}.*?\\end\{omsources\}",
    r"\\om(?:codes?|output)(?:\[[^\]]*\])?\{[^{}]*\}",
]
