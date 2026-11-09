import torch
from lab.base_model import base_model
from lab.corpus import batch, load_corpus
from lab.distill import continue_text, path_kl, soft_kl

teacher, _ = base_model("base")
corpus = load_corpus()
# 64 held-out prompts of 32 tokens
held = batch(corpus.val, 32, 64, torch.Generator().manual_seed(99))[0]
print("SMALL's base model before:", path_kl(base_model("small")[0], teacher, held))
for mode in ("off", "on"):
    student, _ = base_model("small")
    opt = torch.optim.AdamW(student.parameters(), lr=5e-4, weight_decay=0.0)
    g = torch.Generator().manual_seed(11)
    for step in range(300):
        if mode == "off":  # windows of the corpus, every position
            x, keep = batch(corpus.train, 64, 16, g)[0], slice(None)
        else:  # the student writes 32 tokens after each prompt; the teacher grades every one
            student.eval()
            x = continue_text(student, batch(corpus.train, 32, 16, g)[0], 32, seed=1000 + step)
            keep = slice(31, -1)
        student.train()
        with torch.no_grad():
            t = teacher(x)
        loss = soft_kl(student(x)[:, keep], t[:, keep]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    student.eval()
    print(f"after 300 steps {mode + '-policy:':<12}", path_kl(student, teacher, held))

# the same runs, cached, three seeds, and the teacher writing
from lab.sft import cached  # noqa: E402

head = f"{'KL after 300 steps':<26}{'on the student path':>24}"
print("\n" + head + f"{'on the teacher path':>24}{'val loss':>18}")
for mode, label in (("off", "corpus windows"), ("on", "student writes"),
                    ("teacher", "teacher writes")):
    runs = [cached("lab.distill:on_policy_trial", seed=s, mode=mode) for s in (1, 2, 3)]
    cells = ["  ".join(f"{r['after'][p]:.3f}" for r in runs)
             for p in ("student path", "teacher path")]
    vals = "  ".join(f"{r['val']:.2f}" for r in runs)
    print(f"{label:<26}{cells[0]:>24}{cells[1]:>24}{vals:>18}")
