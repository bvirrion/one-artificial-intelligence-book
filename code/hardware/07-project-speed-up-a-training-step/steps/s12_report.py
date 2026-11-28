"""The speed report, read from the captured outputs of s04-s11: each change, its interval, its
answer, the decision, and the change it stands for on a GPU. Nothing is measured here."""
import re
from pathlib import Path

OUT = Path(__file__).parents[1] / "outputs"
CHANGES = [  # step, name printed there, what the change stands for on a GPU
    ("s05_fused_adamw", "AdamW foreach", "multi-tensor optimiser kernels"),
    ("s05_fused_adamw", "AdamW fused", "one fused optimiser kernel"),
    ("s06_attention", "SDPA attention", "a fused attention kernel (FlashAttention)"),
    ("s07_wrong_mask", "SDPA, no causal mask", "nothing: a different model"),
    ("s09_bf16", "bfloat16 autocast", "16-bit matrix units (not on this CPU)"),
]
PATTERN = (r"{}:\n  time / baseline ([\d.]+) \[([\d.]+), ([\d.]+)\]: ([a-z ]+)\n"
           r"  losses, 200 steps: max \|difference\| ([\d.e+-]+): ([a-zA-Z -]+)")


def decide(time, same):
    if same == "DIFFERENT":
        return "REJECT: changes the answer"
    if time == "higher":
        return "REJECT: slower"
    if time != "lower":
        return "REJECT: not shown faster"
    return "KEEP"


for stem, name, gpu in CHANGES:
    m = re.search(PATTERN.format(re.escape(name)), (OUT / f"{stem}.txt").read_text())
    ratio, low, high, time, diff, same = m.groups()
    print(f"{name:21s} {ratio} [{low}, {high}]  {same:13s}  {decide(time, same)}")
    print(f"{'':21s} on a GPU: {gpu}")
floor = float(re.search(r"floor from s02: ([\d.]+)", (OUT / "s04_acceptance.txt").read_text())[1])
text = (OUT / "s08_compile.txt").read_text()
e = float(re.search(r"steady step: eager ([\d.]+) ms", text)[1]) / 1e3
ratio, low, high = re.search(r"compiled / eager ([\d.]+) \[([\d.]+), ([\d.]+)\]", text).groups()
cost = float(re.search(r"compile cost: ([\d.]+) s", text)[1])


def break_even(cost, saving):
    """Steps after which a one-off cost is paid back by a saving per step (both in seconds)."""
    return f"{cost / saving:,.0f}" if saving > 0 else "never"


shown = "lower" if float(high) < 1 - floor else "no difference shown"
print(f"{'torch.compile':21s} {ratio} [{low}, {high}]  within margin  "
      f"{decide(shown, 'within margin')}")
print(f"{'':21s} break-even steps: {break_even(cost, e * (1 - float(low)))} at best, "
      f"{break_even(cost, e * (1 - float(ratio)))} at the median, "
      f"{break_even(cost, e * (1 - float(high)))} at worst")
print(f"{'':21s} on a GPU: generated fused kernels, CUDA graphs")
together = (OUT / "s11_together.txt").read_text()
rows = re.findall(r"(.+): measured ([\d.]+) \[([\d.]+), ([\d.]+)\].*\n.*: ([a-zA-Z -]+)\n"
                  r"  first step ([\d.]+) s", together)
for name, r, lo, hi, same, _ in rows:
    shown = "lower" if float(hi) < 1 - floor else "no difference shown"
    print(f"{name:29s}{r} [{lo}, {hi}]  {same:13s}  {decide(shown, same)}")
(_, r2, *_), (_, r3, _, _, _, first3) = rows
extra = float(first3) - float(r3) * e  # what compiling the combination cost
print(f"compile on top of SDPA + fused AdamW pays back after "
      f"{break_even(extra, e * (float(r2) - float(r3)))} steps, at the medians")
