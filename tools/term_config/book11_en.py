"""Book 11 -- en. Curation only; the rules live in tools/termlink/.

STOP keeps a term linkable in its own chapter and nowhere else; DROP removes it everywhere.
  python3 tools/link_defined_terms.py --book 11 --unwrap --apply
  python3 tools/link_defined_terms.py --book 11 --apply
"""
AMBIG_POLICY = "drop"
STOP = set()
DROP = set()
NO_CAPITAL = set()
EXTRA = {}
EXTRA_PROTECT = [r"\\begin\{omsources\}.*?\\end\{omsources\}",  # no links in source titles
                 r"\\sfield\{[^{}]*\}",  # nor in paper-file field names
                 r"`grokking'"]  # nor inside Power et al.'s quoted abstract (ch. 28)
