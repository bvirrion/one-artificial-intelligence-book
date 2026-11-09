from lab.base_model import base_model, base_report, full_loss
from lab.corpus import load_corpus
from lab.ddp import digest

model, tok = base_model("base")
report = base_report("base")
print(f"config {report['config']}")
print(f"{report['parameters']:,} parameters, {report['steps']:,} steps, {report['tokens_seen']:,} tokens, "
      f"{report['epochs']:.2f} epochs")
print(f"digest of the loaded weights {digest(model)}, in the report {report['digest']}")
corpus = load_corpus("base")
print(f"val, every token: report {report['val']:.4f}, recomputed {full_loss(model, corpus.val):.4f}")
print(f"val, 256 fixed windows {report['val_fixed_windows']:.4f}, "
      f"their last position {report['val_last_position']:.4f}")
print(f"train {report['train']:.4f}")
print(f"{report['chars_per_token']:.3f} characters per token, {report['bits_per_char']:.3f} bits per character")
for domain, loss in sorted(report["val_by_domain"].items(), key=lambda item: item[1]):
    print(f"  {domain:10s} {loss:.3f}")
