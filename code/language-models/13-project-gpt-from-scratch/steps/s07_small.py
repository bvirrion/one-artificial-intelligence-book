from lab.base_model import base_report
from lab.baseline import score_ladder
from lab.corpus import load_corpus

report = base_report("small")
curve = report["curve"]
print("small, validation on 256 fixed windows")
for step, train, val in zip(curve["steps"], curve["train"], curve["val"], strict=True):
    if step % 1000 == 0:
        print(f"  step {step:5d}  train {train:.3f}  val {val:.3f}")
corpus = load_corpus("base")
ladder = score_ladder(corpus.train, 528, val=corpus.val)
print(f"small on all of val {report['val']:.3f}; 3-gram mixture {ladder['3-gram']:.3f}; "
      f"back-off {ladder['backoff']:.3f}")
