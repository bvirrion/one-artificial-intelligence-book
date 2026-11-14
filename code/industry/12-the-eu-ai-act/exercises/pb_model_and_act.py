"""Weekend problem: a hypothetical dense model of 70B parameters, pre-trained on 15T tokens with
8,192 H100 for 25 days at a stated 38 % utilisation, fine-tuned on 1T tokens, and trained on
synthetic data whose generation took 2e24 FLOP of forward passes and is not published. Every
input is invented; the rules applied are the Act's and the guidelines' as read for this chapter."""
from datetime import date

P, D_PRE, D_FT = 70e9, 15e12, 1e12
GPUS, DAYS, U_STATED, U_GUIDE, PEAK = 8192, 25, 0.38, 0.50, 989e12
SYNTHETIC = 2e24
PRESUMPTION, INDICATIVE = 1e25, 1e23

arch_pre, arch_ft = 6 * P * D_PRE, 6 * P * D_FT
gpu_seconds = GPUS * DAYS * 86400
hw_stated, hw_guide = gpu_seconds * PEAK * U_STATED, gpu_seconds * PEAK * U_GUIDE
print(f"1. pre-training: 6PD {arch_pre:.2e}; hardware at 38% {hw_stated:.2e}, at 50% {hw_guide:.2e}")
print(f"2. fine-tuning: {arch_ft:.2e}; synthetic data generation: {SYNTHETIC:.2e}")
param_only = arch_pre + arch_ft
print(f"3. compute of parameter updates only: {param_only:.2e}"
      f" ({'above' if param_only > INDICATIVE else 'below'} 10^23)")
for label, pre in (("6PD", arch_pre), ("hardware 38%", hw_stated), ("hardware 50%", hw_guide)):
    cum = pre + arch_ft + SYNTHETIC
    margin = PRESUMPTION / cum
    band = "yes" if 0.7 * cum <= PRESUMPTION <= 1.3 * cum else "no"
    print(f"4. cumulative, {label:12}: {cum:.2e}; 10^25 / estimate = {margin:.3f};"
          f" 10^25 within 30%: {band}")
print(f"5. 6PD and 38% differ by {hw_stated / arch_pre:.3f}x on pre-training")
rate = GPUS * PEAK * U_GUIDE
print(f"6. at 50% the pre-training alone would pass 10^25 on day {PRESUMPTION / rate / 86400:.1f}"
      f" of {DAYS}: it does not")
release = date(2027, 3, 1)
for name, start in (("GPAI obligations", date(2025, 8, 2)), ("Annex III high-risk", date(2027, 12, 2))):
    state = "already apply" if release >= start else f"apply {(start - release).days} days later"
    print(f"7. released {release}: {name} (from {start}) {state}")
cum_6pd = arch_pre + arch_ft + SYNTHETIC
print(f"8. a modifier becomes a provider above a third of {cum_6pd:.2e}: {cum_6pd / 3:.2e} FLOP,"
      f" {cum_6pd / 3 / (6 * P) / 1e12:.1f}T tokens of fine-tuning")
public = arch_pre + arch_ft
print(f"9. if the synthetic data were published: {public:.2e}, 10^25 / estimate ="
      f" {PRESUMPTION / public:.3f}")
