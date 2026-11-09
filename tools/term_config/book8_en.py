"""Book 8 -- en. Curation only; the rules live in tools/termlink/.

STOP keeps a term linkable in its own chapter and nowhere else; DROP removes it everywhere.
  python3 tools/link_defined_terms.py --book 8 --unwrap --apply
  python3 tools/link_defined_terms.py --book 8 --apply
"""
AMBIG_POLICY = "drop"
STOP = set()
DROP = set()
NO_CAPITAL = set()
EXTRA = {}
# \texttt is not protected by tools/termlink/protect.py (Book 1 trap). The reading
# lists (omsources) are titles, not prose: no links inside them (Book 2 trap).
# DROP cannot reach inflected forms: add those here.
# Box titles (failure, dated, paper-file, weekend problem) never carry a link (coordinator, 2026-11-06).
EXTRA_PROTECT = [r"\\texttt\{(?:[^{}]|\{[^{}]*\})*\}", r"\\begin\{omsources\}.*?\\end\{omsources\}",
                 r"\\begin\{(?:failure|dated)\}\{[^{}]*\}\{(?:[^{}]|\{[^{}]*\})*\}",
                 r"\\begin\{paperfile\}\{(?:[^{}]|\{[^{}]*\})*\}",
                 r"\\begin\{problem\}\[\{(?:[^{}]|\{[^{}]*\})*\}\]"]
