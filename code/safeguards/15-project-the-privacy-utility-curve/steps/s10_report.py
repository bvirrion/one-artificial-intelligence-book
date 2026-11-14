import math

from project import DELTA, epsilon, scores, summary

SIGMA = 4.0  # the chosen point, trained on deduplicated lines
d, plain = summary(scores(SIGMA, dedup=True)), summary(scores(0.0, dedup=True))
eps = epsilon(SIGMA, dedup=True)
print(f"chosen: noise {SIGMA}, deduplicated; epsilon {eps:.2f} per line, delta {DELTA:g}")
print(f"utility: loss on outsiders {d['loss']:.3f}, against {plain['loss']:.3f} not private")
print(f"protects each line: any test of it has TPR <= {math.exp(eps):.1f} FPR + delta")
print(f"  measured: membership AUC {d['auc']:.3f};"
      f" {d['tpr']:.1%} of members at 0.1% false positives")
print(f"  planted secrets: {d['16x']:.2f} and {d['once']:.2f} bits,"
      f" never trained on {d['control']:.2f}")
print(f"does not protect: a person on k lines (epsilon k x {eps:.2f}); what the")
print("  population shares; what the public base model knew; code the audit never ran")
