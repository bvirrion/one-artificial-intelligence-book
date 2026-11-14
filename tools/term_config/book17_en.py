"""Book 17 -- en. Curation only; the rules live in tools/termlink/.

STOP keeps a term linkable in its own chapter and nowhere else; DROP removes it everywhere.
  python3 tools/link_defined_terms.py --book 17 --unwrap --apply
  python3 tools/link_defined_terms.py --book 17 --apply
"""
AMBIG_POLICY = "drop"
# "faithful" alone is ch. 13's sense (of a chain of thought); elsewhere it is an explanation's, so link it there only.
STOP = {"faithful"}
DROP = set()
NO_CAPITAL = set()
EXTRA = {}
# Box titles, reading lists and problem titles are never linked (as in Book 9). Homographs, masked where the
# sense is not this book's: "feature" of an input (Book 2's sense) against a feature of a representation (ch. 5);
# "aligned" as vectors are, against a model aligned with a target (ch. 10); "faithful" of an explanation (ch. 1).
EXTRA_PROTECT = [r"\\begin\{omsources\}.*?\\end\{omsources\}",
                 r"\\begin\{(?:failure|dated)\}\{[^{}]*\}\{(?:[^{}]|\{[^{}]*\})*\}",
                 r"\\begin\{paperfile\}\{(?:[^{}]|\{[^{}]*\})*\}",
                 r"\\begin\{problem\}\[\{(?:[^{}]|\{[^{}]*\})*\}\]",
                 r"\\iqroles\{[^{}]*\}", r"figdata/[^{}\s]*",
                 r"(?:input|prompt|incidental) features?",
                 r"\bfeatures?(?= (?:unrelated|that separate|of the system message|of the input|that should not"
                 r"|that the deployment|each analogy|of the real problem))",
                 r"carries a particular feature", r"basis-aligned", r"are aligned, which", r"most faithful",
                 r"triggers the payload", r"in this debate"]
