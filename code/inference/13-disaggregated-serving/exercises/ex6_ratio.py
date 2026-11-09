"""Exercise 6: how many of the four GPUs should prefill? The split's goodput at 200 Gb/s for each choice, against the
prompt's length, and the share of each pool's time that is busy at the best rate."""
from _sim import simulator

sim = simulator()
GPU = sim["GPU"]
print("prompt   1+3     2+2     3+1   (requests/s)   prefill and decode work per request (s)")
for prompt in (512, 1024, 2048, 4096):
    rates = [sim["goodput"](lambda t, p=p: sim["split"](t, p, 4 - p, 200e9 / 8), prompt)
             for p in (1, 2, 3)]
    pre = GPU.prefill(prompt)
    dec = 255 * (GPU.t_a / 64 + GPU.t_b + GPU.per_ctx * (prompt + 128))  # a share of a 64-row step
    print(f"{prompt:6} " + " ".join(f"{r:7.1f}" for r in rates) + f"   {pre:23.3f} {dec:9.3f}")
