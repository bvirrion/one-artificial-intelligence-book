from lab.scaling import GridPoint, run_point

point = GridPoint.tier("G3", 2**18)  # G3, the book's model, on 262,144 tokens: 256 updates of 16 windows of 64
cfg = point.config()
print(f"{point.name}: d {point.d}, {point.heads} heads, {point.blocks} blocks; {point.tokens:,} tokens, "
      f"{point.steps} updates; peak {cfg.peak:g}, warmup {cfg.warmup}, floor {cfg.peak * cfg.floor:g}")
r = run_point(point)  # trained once, in a pinned subprocess; read from .lab-cache/scaling/ after that
print(f"parameters {r['parameters']:,} ({r['non_embedding']:,} outside the embeddings and the head)")
print(f"held-out loss {r['held_out']:.4f}; training loss of the last tenth {r['train']:.4f}; "
      f"fingerprint {r['digest']}")
