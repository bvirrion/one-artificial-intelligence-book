"""Book 9 -- en. Curation only; the rules live in tools/termlink/.

STOP keeps a term linkable in its own chapter and nowhere else; DROP removes it everywhere.
  python3 tools/link_defined_terms.py --book 9 --unwrap --apply
  python3 tools/link_defined_terms.py --book 9 --apply
"""
AMBIG_POLICY = "drop"
STOP = set()
DROP = {"weak"}  # the adjective; "weak test" stays linked
NO_CAPITAL = set()
EXTRA = {}
# \texttt is protected; so are the reading lists (omsources), box titles (failure, dated, paper-file,
# weekend problem) and listing paths (coordinator, 2026-11-06). DROP cannot reach inflected forms: add those here.
EXTRA_PROTECT = [r"\\texttt\{(?:[^{}]|\{[^{}]*\})*\}", r"\\begin\{omsources\}.*?\\end\{omsources\}",
                 r"\\begin\{(?:failure|dated)\}\{[^{}]*\}\{(?:[^{}]|\{[^{}]*\})*\}",
                 r"\\begin\{paperfile\}\{(?:[^{}]|\{[^{}]*\})*\}",
                 r"\\begin\{problem\}\[\{(?:[^{}]|\{[^{}]*\})*\}\]",
                 r"\\om(?:code|codes|output)(?:\[[^\]]*\])?\{[^{}]*\}", r"\\iqroles\{[^{}]*\}",
                 r"figdata/[^{}\s]*"]  # a data path, as in \pgfplotstableread{figdata/...}
