"""Book 5 -- en. Curation only; the rules live in tools/termlink/.

STOP keeps a term linkable in its own chapter and nowhere else; DROP removes it everywhere.
  python3 tools/link_defined_terms.py --book 5 --unwrap --apply
  python3 tools/link_defined_terms.py --book 5 --apply
"""
AMBIG_POLICY = "drop"
STOP = set()
DROP = set()
NO_CAPITAL = set()
EXTRA = {}
EXTRA_PROTECT = [
    # a listing's or an output's file path is never linked (lab/retrieval.py was, 2026-11-06)
    r'\\om(?:codes?|output)\{[^{}]*\}',
    # nor a box title: failure and dated titles (the second argument; paper-file and
    # problem titles are masked by the base rules) carry no term links (rule, 2026-11-06)
    r'\\begin\{(?:failure|dated)\}\{[^{}]*\}\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}',
    # nor a source's title
    r'\\begin\{omsources\}.*?\\end\{omsources\}',
]
