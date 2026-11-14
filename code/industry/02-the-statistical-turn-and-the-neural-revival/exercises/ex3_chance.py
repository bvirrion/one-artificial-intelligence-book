"""Exercise 3: the top-k error of a uniform guess, for 10 classes and for ImageNet's 1,000,
and our classifier's top-1 and top-5 error from step 6."""
from common import step

for classes in (10, 1000):
    print(f"{classes:4} classes: uniform guess top-1 error {1 - 1 / classes:.1%}, top-5 {1 - 5 / classes:.1%}")
s = step("s06_topk.py")
for k in (1, 5):
    print(f"our digits classifier: top-{k} error {s['top_k_error'](s['scores'], s['y'][s['test']], k):.2%}")
