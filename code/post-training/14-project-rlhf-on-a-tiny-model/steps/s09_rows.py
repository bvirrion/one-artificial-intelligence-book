from s05_dashboard import epoch_batches
from s06_fault import fast_batches

# Search 3: rows whose every field names the row it came from, through each batcher. A side is
# right when its prompt and its reply carry the same row number.
tagged = [(f"p{i}", f"a{i}", f"b{i}", 1) for i in range(2000)]
for batches in (epoch_batches, fast_batches):
    (cp, cr), (rp, rr) = next(batches(tagged, 64, 0))
    print(f"{batches.__name__}, first batch, first three rows:")
    for i in range(3):
        print(f"  chosen ({cp[i]}, {cr[i]})   rejected ({rp[i]}, {rr[i]})")
    late = sum(cp[i] == rp[i + 1] for i in range(63))
    print(f"  chosen prompt = the next row's prompt: {late} of 63 rows")
    out = {"chosen": 0, "rejected": 0}
    for _, (chosen, rejected) in zip(range(31), batches(tagged, 64, 0), strict=False):
        for side, (prompts, replies) in (("chosen", chosen), ("rejected", rejected)):
            out[side] += sum(p[1:] != r[1:] for p, r in zip(prompts, replies, strict=True))
    print(f"  out of step over one epoch of {31 * 64} rows: chosen {out['chosen']}, "
          f"rejected {out['rejected']}")
