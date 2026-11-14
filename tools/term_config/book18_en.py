"""Book 18 -- en. Curation only; the rules live in tools/termlink/.

STOP keeps a term linkable in its own chapter and nowhere else; DROP removes it everywhere.
  python3 tools/link_defined_terms.py --book 18 --unwrap --apply
  python3 tools/link_defined_terms.py --book 18 --apply
"""
AMBIG_POLICY = "drop"
STOP = set()
DROP = set()
NO_CAPITAL = set()
EXTRA = {}
EXTRA_PROTECT = []
