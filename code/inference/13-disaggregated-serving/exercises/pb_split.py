"""Weekend problem: should you split? From the public constants of s12 to the crossover in prompt-to-output ratio at
which four GPUs split into prefill and decode serve more requests within the limits than four co-located GPUs, and
how the crossover moves with the link's bandwidth. Exact; about three minutes."""
from _sim import simulator

sim = simulator()
GPU, KV = sim["GPU"], sim["KV_PER_TOKEN"]
OUTPUT, PROMPTS = 256, (512, 1024, 1536, 2048, 2560, 3072, 4096)
LINKS = {"25 Gb/s": 25e9 / 8, "100 Gb/s": 100e9 / 8, "200 Gb/s": 200e9 / 8, "400 Gb/s": 400e9 / 8,
         "600 GB/s": 600e9}

print("== Part I: the two phases on one GPU")
for prompt in (512, 2048, 4096):
    print(f"prefill of {prompt}: {1000 * GPU.prefill(prompt):6.1f} ms; a decode step of 64 rows at that"
          f" context: {1000 * GPU.step(64, 64 * prompt):5.2f} ms")
print("== Part II: the transfer of one prompt, against the limits (40 ms mean gap, 200 ms pause)")
for prompt in (512, 2048, 4096):
    cells = "  ".join(f"{name} {1000 * prompt * KV / rate:7.1f}" for name, rate in LINKS.items())
    print(f"{prompt:5} tokens, {prompt * KV / 1e9:5.2f} GB: {cells} (ms)")
print("== Part III: goodput, requests per second, output 256")
co = {p: sim["goodput"](lambda t: sim["colocated"](t, 4), p) for p in PROMPTS}
print("prompt  ratio  co-located  " + "  ".join(f"{n:>9}" for n in LINKS))
split = {n: {p: sim["best_split"](p, rate)[0] for p in PROMPTS} for n, rate in LINKS.items()}
for p in PROMPTS:
    print(f"{p:6} {p / OUTPUT:6.0f} {co[p]:11.2f}  " + "  ".join(f"{split[n][p]:9.2f}" for n in LINKS))
print("== Part IV: the crossover, the smallest ratio from which the split serves more")
for n in LINKS:
    wins = [p for p in PROMPTS if split[n][p] > co[p] and all(split[n][q] > co[q] for q in PROMPTS if q >= p)]
    print(f"{n:>9}: " + (f"from {wins[0]} tokens, a ratio of {wins[0] / OUTPUT:.0f}" if wins else "never here"))
