"""Book 3 -- en. Curation only; the rules live in tools/termlink/.

STOP keeps a term linkable in its own chapter and nowhere else; DROP removes it everywhere.
  python3 tools/link_defined_terms.py --book 3 --unwrap --apply
  python3 tools/link_defined_terms.py --book 3 --apply
"""
AMBIG_POLICY = "drop"
# Everyday words, or words with a second sense in this book: linked only in the chapter that defines them.
# "value" and "key" are everywhere; "module" is also Python's; "view" is also an augmented view (ch. 24);
# "padding" is also a sequence's pad tokens (chs. 19-22); "interpolating" is also a path between minima (ch. 26).
STOP = {"value", "key", "view", "view (of an array)", "module", "device", "storage", "depth", "width", "representation",
        "filter", "reduction", "lazy", "bottleneck", "gain", "interpolating", "padding", "Padding"}
DROP = set()
NO_CAPITAL = set()
EXTRA = {}
EXTRA_PROTECT = [
    # code identifiers, listing and output paths are never linked (Book 1 trap)
    r"\\texttt\{(?:[^{}]|\{[^{}]*\})*\}",
    r"\\om(?:codes?|output)(?:\[[^\]]*\])?\{[^{}]*\}",
    # no term links in box titles (coordinator, 2026-11-06): failure and dated titles are the second
    # argument, paper-file titles the first, weekend-problem titles the braced optional argument
    r"\\begin\{(?:failure|dated)\}\{[^{}]*\}\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}",
    r"\\begin\{paperfile\}\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}",
    r"\\begin\{problem\}\[\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}\]",
    # field headings of paper files and builds, and interview roles
    r"\\[sb]field\{[^{}]*\}", r"\\iqroles\{[^{}]*\}",
    # a heading two braces deep: the base rule nests one level, so \section{\texorpdfstring{\texttt{detach}}{detach} ...}
    # had its PDF-bookmark argument linked (ch. 5)
    r"\\(?:chapter|section|subsection)\*?\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}",
    # ch. 25's momentum copy or teacher is an exponential moving average of weights, not the optimiser's momentum
    r"\bmomentum (?=copy|teacher)",
    # nor a source's title
    r"\\begin\{omsources\}.*?\\end\{omsources\}",
]
