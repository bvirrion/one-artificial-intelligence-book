from lab.base_model import base_model
from lab.directions import fit_probe
from probe_data import doc_split, features, labels, windows

model, tok = base_model("base")
w = windows()
x, test = features(model, w, ["resid.3"])["resid.3"], doc_split(w)
y = labels(w, "next is a digit")  # every row, as drawn: 2.4 % are positive
probe = fit_probe(x[~test], y[~test])
guess = probe.predict(x[test])
truth = y[test]
print(f"test rows {len(truth)}, digits next {int(truth.sum())}")
print(f"accuracy {probe.accuracy(x[test], truth):.3f}, "
      f"always 'no' {(truth == 0).float().mean():.3f}")
hit = (guess[truth == 1] == 1).float().mean()
false = (guess[truth == 0] == 1).float().mean()
print(f"digits found (recall) {hit:.3f}; non-digits flagged {false:.3f}")
