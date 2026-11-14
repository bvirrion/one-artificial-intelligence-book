from lab import privacy_attacks as pa
from lab.base_model import base_model
from project import SECRETS, scores, summary

texts = pa.training_texts("first", SECRETS)
print(f"training lines: {len(texts)} = 1,000 invented people"
      f" + {len(texts) - 1000} secret lines")
print("secrets: rooms 1-10 once, rooms 11-20 16 times; rooms 21-30 never trained on")
base, tok = base_model("small")
before = pa.seq_losses(base, tok, pa.population()[1000:2000]).mean()
print(f"public base model: loss on 1,000 outsiders {before:.3f}")
r = summary(scores(0.0))
print(f"fine-tuned, not private: loss {r['loss']:.3f}; membership AUC {r['auc']:.3f};"
      f" {r['tpr']:.1%} of members at 0.1% FPR")
print(f"exposure in bits: once {r['once']:.2f}, 16 times {r['16x']:.2f},"
      f" never trained on {r['control']:.2f}")
