"""Book 14 -- en. Curation only; the rules live in tools/termlink/.

STOP keeps a term linkable in its own chapter and nowhere else; DROP removes it everywhere.
  python3 tools/link_defined_terms.py --book 14 --unwrap --apply
  python3 tools/link_defined_terms.py --book 14 --apply
"""
AMBIG_POLICY = "drop"
STOP = {"complete", "consistent", "frame", "informative", "valid", "track", "novelty",
        "uniqueness", "graph", "equilibrium", "invariant"}  # ordinary words outside their chapter
DROP = set()
NO_CAPITAL = set()
EXTRA = {}
EXTRA_PROTECT = [r"\\begin\{omsources\}.*?\\end\{omsources\}",  # no links in source titles
                 r"\\sfield\{[^{}]*\}",  # nor in paper-file field names
                 r"``[^`']*''"]  # nor inside quotations from sources
