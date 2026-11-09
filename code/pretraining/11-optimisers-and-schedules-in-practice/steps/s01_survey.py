"""Optimiser settings of five published pretraining runs, as their papers state them; "-" where a paper is silent."""
RUNS = [  # run, optimiser, peak lr, betas, epsilon, warmup, decay to (fraction of the peak), weight decay, clip
    ("GPT-NeoX-20B", "AdamW", 9.7e-5, "0.9, 0.95", "1e-8", "1% of steps", "cosine, 0.10", 0.01, 1.0),
    ("BLOOM-176B", "Adam", 6e-5, "0.9, 0.95", "-", "375M tokens", "cosine, 0.10", 0.1, 1.0),
    ("LLaMA-7B", "AdamW", 3e-4, "0.9, 0.95", "-", "2,000 steps", "cosine, 0.10", 0.1, 1.0),
    ("LLaMA-65B", "AdamW", 1.5e-4, "0.9, 0.95", "-", "2,000 steps", "cosine, 0.10", 0.1, 1.0),
    ("OLMo-7B", "AdamW", 3e-4, "0.9, 0.95", "1e-5", "5,000 steps", "linear, 0.10", 0.1, 1.0),
    ("Llama 3 405B", "AdamW", 8e-5, "-", "-", "8,000 steps", "cosine, 0.01, then 0", None, None),
]
print(f"{'run':<14}{'optimiser':<10}{'peak lr':>8}  {'betas':<11}{'eps':<6}{'warmup':<13}{'decay to':<22}"
      f"{'wd':>5}{'clip':>5}")
for run, opt, lr, betas, eps, warmup, decay, wd, clip in RUNS:
    print(f"{run:<14}{opt:<10}{lr:8.1e}  {betas:<11}{eps:<6}{warmup:<13}{decay:<22}"
          f"{'-' if wd is None else wd:>5}{'-' if clip is None else clip:>5}")
lrs = sorted(r[2] for r in RUNS)
print(f"peak learning rates from {lrs[0]:.1e} to {lrs[-1]:.1e}: a factor of {lrs[-1] / lrs[0]:.1f}")
print(f"beta2 = 0.95 in {sum(r[3] == '0.9, 0.95' for r in RUNS)} of {len(RUNS)} rows; the PyTorch default is 0.999")
