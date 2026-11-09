"""Exercise 7: mix held-in corpus text into the fine-tuning batches, and measure both sides of the trade."""
from lab.sft import cached

print("share of text  windows  held-out text loss before -> after  task score  stop")
for share in (0.0, 0.25, 0.5):
    r = cached("lab.sft:rehearsal_trial", share=share)
    loss = f"{r['before']:.3f} -> {r['after']:.3f}"
    print(f"{share:>13.2f}  {r['windows']:>7}  {loss:<34}  {r['score']:.2f}  {r['stop']:.2f}")
