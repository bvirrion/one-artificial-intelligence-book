from lab.accounting import arithmetic_intensity, flops, memory_bytes
from lab.gpt import GPTConfig

lengths = (1, 16, 64, 128, 256, 512, 1024, 2048)
print("forward FLOPs per byte of parameters and activations, one sequence of T tokens")
print("      d " + "".join(f"{f'T={T}':>8s}" for T in lengths))
for d in (128, 512, 2048):
    row = [arithmetic_intensity(GPTConfig(528, d, d // 32, 4, T), T) for T in lengths]
    print(f"{d:7d} " + "".join(f"{x:8.1f}" for x in row))
cfg = GPTConfig(528, 512, 16, 4, 2048)
for T in (128, 2048):
    memory = memory_bytes(cfg, 1, T, optimiser=None)
    attention = 2 * cfg.layers * cfg.heads * T * T * 4
    print(f"d=512, T={T}: parameters {memory['parameters']:,} bytes, activations {memory['activations']:,}, "
          f"of which attention weights {attention / memory['activations']:.0%}; FLOPs {flops(cfg, T)['total']:,}")
