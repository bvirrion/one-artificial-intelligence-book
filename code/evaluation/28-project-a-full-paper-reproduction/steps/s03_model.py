from grokking import MAIN, first, run
from lab.gpt import GPT, GPTConfig

net = GPT(GPTConfig(vocab_size=MAIN["p"] + 1, d=MAIN["d"], heads=4, layers=1, block_size=3))
print(f"one block, width {MAIN['d']}, 4 heads: {sum(w.numel() for w in net.parameters()):,} "
      "parameters")
print("training: full batch, AdamW, lr", MAIN["lr"], "weight decay", MAIN["decay"],
      f"betas (0.9, 0.98), budget {MAIN['steps']:,} steps")
log = run()  # cached: trained once by fill_cache.py
print(f"seed 0: training accuracy 0.99 at step {first(log, 'train')}, held-out accuracy 0.99 "
      f"at step {first(log, 'test')}")
