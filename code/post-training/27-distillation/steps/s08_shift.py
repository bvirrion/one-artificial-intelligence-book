import torch
import torch.nn.functional as F
from lab.base_model import SMALL, base_model
from lab.corpus import batch, load_corpus
from lab.distill import distill, soft_kl
from lab.gpt import GPT
from lab.sft import cached

right = cached("lab.distill:text_trial", seed=1, mode="soft")
# teacher logits one position late
shifted = cached("lab.distill:text_trial", seed=1, mode="soft", shift=1)
print(f"{'teacher logits':<26}{'val loss':>10}{'KL to the teacher, held out':>30}")
for name, r in (("aligned", right), ("one position late", shifted)):
    print(f"{name:<26}{r['val']:>10.3f}{r['held'][1]:>30.3f}")

teacher, _ = base_model("base")
corpus = load_corpus()
# one fixed batch of training windows
x, y = batch(corpus.train, 64, 16, torch.Generator().manual_seed(5))
with torch.no_grad():
    t = teacher(x)
# what each run is told the teacher said
targets = {0: t, 1: torch.cat([t[:, :1], t[:, :-1]], dim=1)}
# the check: stored targets scored against the batch's own next tokens
for shift, z in targets.items():
    print(f"stored targets, shift {shift}: next-token loss "
          f"{F.cross_entropy(z.flatten(0, 1), y.flatten()).item():.2f}")
print("\non one batch of training windows at steps 100, 200, 300: the KL the run sees / the "
      "next-token loss")
for shift in (0, 1):
    torch.manual_seed(1)
    student, seen = GPT(SMALL), []

    def record(step, student=student, shift=shift, seen=seen):
        with torch.no_grad():
            logits = student(x)
            seen.append((step, soft_kl(logits, targets[shift]).mean().item(),
                         F.cross_entropy(logits.flatten(0, 1), y.flatten()).item()))

    distill(student, teacher, corpus.train, 300, mode="soft", T=1.0, shift=shift,
            record=record, every=100)
    print(f"shift {shift}: " + "    ".join(f"{kl:.3f} / {ce:.2f}" for _, kl, ce in seen))
