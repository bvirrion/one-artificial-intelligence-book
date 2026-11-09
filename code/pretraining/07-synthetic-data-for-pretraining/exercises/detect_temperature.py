"""Exercise 7: the detector of s11 against text sampled at temperatures 0.7 and 1.0 by the first model of s08."""
import numpy as np
from _step import run
from sklearn.linear_model import LogisticRegression

ns = run("s08_own_text.py", stop="own = sample_text(first")
first, tok, generate, torch = ns["first"], ns["tok"], ns["generate"], ns["torch"]
det = run("s11_detect.py", stop="X = np.array")
windows, features, real = det["windows"], det["features"], det["real"]
prompt = torch.tensor([tok.encode("\n\n")] * 800)
for temperature in (0.7, 1.0):
    rows = generate(first, prompt, 256, temperature=temperature, seed=4)[:, prompt.shape[1]:].tolist()
    fake = [i for row in rows for i in tok.encode(tok.decode(row) + "\n\n")]
    X = np.array([features(w) for w in windows(real, 3000) + windows(fake, 3000)])
    y = np.array([0] * 3000 + [1] * 3000)
    order = np.random.default_rng(0).permutation(len(y))
    clf = LogisticRegression(max_iter=2000, C=10.0).fit(X[order[:4000]], y[order[:4000]])
    print(f"temperature {temperature}: accuracy {clf.score(X[order[4000:]], y[order[4000:]]):.3f}"
          f" on 2,000 held-out windows; the text: {ascii(tok.decode(rows[0])[:80])}")
