"""What triton.autotune would do with s07's kernel: time every config on the device and keep the
fastest. With no GPU there is nothing to time, so this chooses by a counted model instead, said
as such: the global bytes each config loads for a 4096^3 product, whether its shared memory fits
(s10's rule), and whether it has enough programs to fill the A100's 108 SMs."""
import triton

M = N = K = 4096
SMS, LIMIT = 108, 163 * 1024
CONFIGS = [triton.Config({"BM": bm, "BN": bn, "BK": bk}, num_warps=w, num_stages=s)
           for bm, bn, bk, w, s in ((32, 32, 16, 4, 2), (64, 64, 32, 4, 3), (128, 64, 32, 4, 3),
                                    (128, 128, 32, 8, 3), (256, 128, 32, 8, 3),
                                    (256, 256, 64, 8, 4))]

print("autotune would time:", len(CONFIGS), "configs, keyed on (M, N, K)")
best = (float("inf"), None)
for cfg in CONFIGS:
    bm, bn, bk = cfg.kwargs["BM"], cfg.kwargs["BN"], cfg.kwargs["BK"]
    programs = triton.cdiv(M, bm) * triton.cdiv(N, bn)
    loaded = programs * K * (bm + bn) * 4      # every program streams its A rows and B columns
    shared = (cfg.num_stages - 1) * (bm * bk + bk * bn) * 4
    ok = shared <= LIMIT and programs >= SMS
    print(f"{bm:3d}x{bn:3d}x{bk:2d}: {programs:5d} programs, {loaded / 2**30:5.2f} GiB loaded,"
          f" {shared / 1024:5.1f} KiB shared, {'candidate' if ok else 'rejected'}")
    if ok and loaded < best[0]:
        best = (loaded, f"{bm}x{bn}x{bk}")
print(f"the model's choice: {best[1]}, the fewest bytes loaded (a model, not a timing)")
