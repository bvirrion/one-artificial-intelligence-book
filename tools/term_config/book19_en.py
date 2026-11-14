"""Book 19 -- en. Curation only; the rules live in tools/termlink/.

STOP keeps a term linkable in its own chapter and nowhere else; DROP removes it everywhere.
  python3 tools/link_defined_terms.py --book 19 --unwrap --apply
  python3 tools/link_defined_terms.py --book 19 --apply
"""
AMBIG_POLICY = "drop"
STOP = set()
DROP = set()
NO_CAPITAL = set()
EXTRA = {}
EXTRA_PROTECT = [r"\\texttt\{(?:[^{}]|\{[^{}]*\})*\}", r"\\begin\{omsources\}.*?\\end\{omsources\}",
                 r"\\begin\{(?:failure|dated)\}\{[^{}]*\}\{(?:[^{}]|\{[^{}]*\})*\}",
                 r"\\begin\{problem\}\[\{(?:[^{}]|\{[^{}]*\})*\}\]",
                 r"\\om(?:code|codes|output)(?:\[[^\]]*\])?\{[^{}]*\}", r"\\iqroles\{[^{}]*\}",
                 r"figdata/[^{}\s]*",
                 # quoted source text is never relinked (a $ stops the match: never consume one)
                 r"``(?:[^`'$]|'(?!'))*''",
                 # "provider" in its everyday sense, not the AI Act's (ch. 12)
                 r"service providers?", r"applicant-tracking providers?", r"content providers?",
                 r"providers? of an algorithmic service", r"required of providers",
                 # "frontier developers" in its everyday sense, not the statutory one (ch. 13)
                 r"frontier developers publish",
                 # the Chinese filing's own fields, not the AI Act's provider (ch. 13)
                 r"the provider, the service's form"]
