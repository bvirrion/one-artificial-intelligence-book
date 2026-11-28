"""Under a byte budget per block, recompute the tensors that free the most bytes per FLOP,
against recomputing the whole block. A block of d = 512, 8 heads, at T = 1024 and T = 128."""
import textwrap

from block import selective, tensors
from lab.gpt import GPTConfig

cfg = GPTConfig(vocab_size=528, d=512, heads=8, layers=1, block_size=1024)
for T in (1024, 128):
    table = tensors(cfg, B=8, T=T)
    total = sum(b for b, _ in table.values())
    forward = sum(f for _, f in table.values())
    print(f"T = {T}: the block keeps {total / 2**20:.0f} MiB; "
          f"its forward is {forward / 1e9:.1f} GFLOP")
    if T == 1024:
        ranked = sorted(table.items(), key=lambda t: -t[1][0] / t[1][1])
        for name, (nbytes, flops) in ranked:
            print(f"  {name:18s} {nbytes / 2**20:4.0f} MiB {flops / 1e6:7.0f} MFLOP "
                  f"{nbytes / flops:7.3f} B/FLOP")
    for share in (0.5, 0.1):
        dropped, kept, flops = selective(table, share * total)
        print(f"  budget {share:.0%}: keep {kept / 2**20:4.0f} MiB, recompute "
              f"{flops / 1e9:5.2f} GFLOP ({100 * flops / forward:4.1f} % of a forward)")
        print(textwrap.fill("recomputed: " + ", ".join(dropped), 86,
                            initial_indent="    ", subsequent_indent="      "))
