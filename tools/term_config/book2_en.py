"""Book 2 -- en. Curation only; the rules live in tools/termlink/.

STOP keeps a term linkable in its own chapter and nowhere else; DROP removes it everywhere.
  python3 tools/link_defined_terms.py --book 2 --unwrap --apply
  python3 tools/link_defined_terms.py --book 2 --apply
"""
AMBIG_POLICY = "drop"
# Everyday words of the trade: linked in their owner chapter only. "margin" also
# names ch. 29's top-two probability gap, a different sense.
# "precision" outside ch. 9 is a Gaussian's inverse variance or a float's width.
STOP = {"label", "feature", "accuracy", "Accuracy", "margin", "precision"}
DROP = set()
NO_CAPITAL = set()
EXTRA = {}
# \texttt is not protected by tools/termlink/protect.py (Book 1 trap); "recall"
# and "recalls" are verbs (chs. 14, 19); ch. 24's "Precisions" are inverse variances.
# DROP cannot reach inflected forms: they are matched at wrap time. The reading
# lists (omsources) are titles, not prose: no links inside them.
EXTRA_PROTECT = [r"\\texttt\{(?:[^{}]|\{[^{}]*\})*\}", r"trees recall", r"\brecalls\b", r"Precisions add",
                 r"\\begin\{omsources\}.*?\\end\{omsources\}",
                 # "evidence" as observed values or log-odds (chs. 22, 23) and as the
                 # everyday word (chs. 21, 25 solutions); ch. 21's definition is the
                 # marginal likelihood, the sense of chs. 24-26 and 30.
                 r"agrees? with the evidence", r"query and the evidence", r"match the evidence", r"pieces of evidence",
                 r"(?:common|rare) evidence", r"evidence of probability", r"probability of the evidence",
                 r"hardly evidence", r"that evidence one step", r"evidence about the state",
                 r"other evidence", r"roll's evidence", r"no evidence about", r"evidence wet",
                 r"evidence is far downstream", r"evidence drifts", r"pool evidence",
                 r"iterations evidence", r"cheapest evidence",
                 # No links in the coloured title bars of boxes: dark blue on gold or
                 # purple is unreadable. And ch. 27's other-sense "calibration".
                 r"\\begin\{(?:failure|dated)\}\{[^{}]*\}\{(?:[^{}]|\{[^{}]*\})*\}",
                 r"\\begin\{paperfile\}\{(?:[^{}]|\{[^{}]*\})*\}",
                 r"\\begin\{problem\}\[\{(?:[^{}]|\{[^{}]*\})*\}\]",
                 r"\\emph\{calibration\} for quantisation"]
