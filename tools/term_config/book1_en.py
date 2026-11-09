"""Book 1 -- en. Curation only; the rules live in tools/termlink/.

STOP keeps a term linkable in its own chapter and nowhere else; DROP removes it everywhere.
  python3 tools/link_defined_terms.py --book 1 --unwrap --apply
  python3 tools/link_defined_terms.py --book 1 --apply
"""
AMBIG_POLICY = "drop"
# Ordinary English words, or words used on almost every page: linked only in the chapter that defines them.
STOP = {"bias", "event", "shape", "matrix", "vector", "norm", "prior", "odds", "bit", "nat", "surprise", "epoch",
        "probability", "residual", "posterior", "likelihood", "shear", "projection", "rank", "derivative",
        "gradient", "variance", "expectation", "curvature", "orthogonal", "transpose", "tensor", "overflow",
        "determinant", "differentiable", "differentiability", "minibatch", "batch size"}
DROP = set()
NO_CAPITAL = set()
EXTRA = {}
# Code in running text: identifiers and file names (np.einsum, exercises/epochs.py) are never prose.
EXTRA_PROTECT = [r"\\texttt\{(?:[^{}]|\{[^{}]*\})*\}"]
