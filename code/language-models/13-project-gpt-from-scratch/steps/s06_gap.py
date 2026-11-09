from lab.base_model import base_report

print("run     tokens seen  epochs   train    val    gap")
for tier in ("small", "base"):
    r = base_report(tier)
    print(f"{tier:6s} {r['tokens_seen']:12,} {r['epochs']:7.2f} {r['train']:7.3f} {r['val']:6.3f} "
          f"{r['val'] - r['train']:6.3f}")
