"""Every number in the answers of Book 21, chapter 12 (Hardware and Kernels): roofline and traffic arithmetic on an
assumed accelerator stated in the stems, occupancy with lab.gpusim's compute capability 8.0 limits, float formats read
from torch, and simulations of rounding. Nothing here is timed: there is no GPU."""
import math

import numpy as np
import torch
from lab.gpusim import CC80, occupancy

PEAK = 1000e12  # FLOP/s, bf16 dense, assumed in the stems
BW = 3.2e12  # bytes/s, assumed in the stems
RIDGE = PEAK / BW


def roof_time(flops, nbytes, peak=PEAK, bw=BW):
    return max(flops / peak, nbytes / bw)


# q1: a normalisation over a bf16 tensor.
def layernorm(rows=8192, cols=4096, flops_per=8):
    n = rows * cols
    nbytes = 4 * n
    return flops_per * n / nbytes, nbytes, nbytes / BW


# q2: a linear layer on M rows.
def linear_intensity(m, k=4096, n=4096, b=2):
    return 2 * m * k * n / (b * (m * k + k * n + m * n))


def ridge_rows(k=4096, n=4096):
    lo, hi = 1, 100_000
    while hi - lo > 1e-6:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if linear_intensity(mid, k, n) < RIDGE else (lo, mid)
    return lo


# q3: a materialised softmax against the product that made it.
def scores(heads=32, t=4096, d=128):
    s_bytes = heads * t * t * 2
    qk_flops = 2 * heads * t * t * d
    softmax_bytes = 2 * s_bytes  # read the scores, write the probabilities
    return s_bytes, qk_flops / PEAK, softmax_bytes / BW


# q4: bias and GELU after a matrix product, unfused and fused.
def epilogue(m=8192, k=4096, n=16384):
    t = m * n * 2
    mm = 2 * m * k * n / PEAK
    unfused = 5 * t  # product writes y; bias reads y writes y2; GELU reads y2 writes z
    fused = 1 * t
    return t, mm, unfused / BW, fused / BW


# q5: an Adam step.
def adam(params=7e9, nbytes_per=28, flops_per=15):
    return flops_per / nbytes_per, params * nbytes_per, params * nbytes_per / BW


# q6: five operations ranked by intensity.
def ranking(t=4096, d=128, tokens=8192, width=4096, vocab=128_000):
    out = {}
    out["embedding lookup"] = 0.0
    out["RMSNorm"] = 6 / 4  # about 6 FLOPs per element, 4 bytes moved per bf16 element
    out["QK^T, scores written"] = t * t * d / (2 * t * d + t * t)  # bf16: 2 T^2 d FLOPs over 2(2Td + T^2) bytes
    out["MLP up-projection"] = linear_intensity(tokens, width, 4 * width)
    out["output projection, vocabulary"] = linear_intensity(tokens, width, vocab)
    return out


# q7: where the time goes at 35 % MFU.
def time_outside(mfu=0.35, matmul_share=0.95, matmul_eff=0.8):
    total = 1 / mfu
    mm = matmul_share / matmul_eff
    return mm / total, (total - mm) / total


# q10: occupancy.
def occ(threads=256, regs=128, shared=48 * 1024):
    return occupancy(CC80, threads, regs, shared)


# q11: launch overhead at decode.
def launches(kernels=30, layers=48, overhead=4e-6, params=1e9):
    n = kernels * layers
    return n, n * overhead, params * 2 / BW


# q13: waves.
def waves(blocks, sms=100, per_sm=2):
    slots = sms * per_sm
    w = math.ceil(blocks / slots)
    return w, blocks / (w * slots)


# q14: attention traffic, materialised against fused.
def attention_traffic(t=8192, d=128, br=128, heads=32):
    std = 8 * t * t  # write S, read S, write P, read P, bf16
    fused = 4 * t * t * d / br + 4 * t * d  # K and V read once per query tile, Q read and O written once
    return std, fused, fused / std, heads * t * t * 2


# q15: tiles that fit.
def tile_bytes(br, bc, d=128):
    return br * d * 2 + 2 * bc * d * 2 + br * bc * 4


# q16: recomputation in the backward pass.
def recompute(t=8192, d=128, heads=32, layers=48):
    fwd, bwd = 4 * t * t * d, 8 * t * t * d
    extra = 2 * t * t * d
    stored = t * t * 2 * heads * layers
    lse = t * 4 * heads * layers
    return extra / (fwd + bwd), stored, lse


# q17: decode with one query per head.
def split_kv(heads=32, batch=1, sms=100, chunks=8):
    blocks = heads * batch
    return blocks / sms, min(1.0, blocks * chunks / sms)


# q18: logits of a large vocabulary.
def logits(tokens=8192, vocab=128_000, chunk=1024):
    return tokens * vocab * 4, chunk * vocab * 4


# q19: intensity of a query tile against K and V.
def tile_intensity(br=128, group=1):
    return br * group


# q20: formats.
FORMATS = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float8 E4M3": torch.float8_e4m3fn,
           "float8 E5M2": torch.float8_e5m2}


def format_table():
    rows = {}
    for name, dt in FORMATS.items():
        fi = torch.finfo(dt)
        rows[name] = (float(fi.max), float(fi.tiny), float(fi.eps))
    return rows


def ulp(x, mant_bits):
    return 2.0 ** (math.floor(math.log2(x)) - mant_bits)


# q21: stochastic rounding of small updates in bfloat16.
def _bf16_neighbours(w):
    lo = np.float32(w).view(np.uint32) & np.uint32(0xFFFF0000)
    lo_f = lo.view(np.float32)
    hi_f = (lo + np.uint32(0x10000)).view(np.float32)
    return lo_f, hi_f


def stochastic(steps=1000, upd=1e-3, trials=2000, seed=0):
    rng = np.random.default_rng(seed)
    rtn = torch.tensor(1.0, dtype=torch.bfloat16)
    for _ in range(steps):
        rtn = (rtn.float() + upd).to(torch.bfloat16)
    w = np.full(trials, 1.0, np.float32)
    for _ in range(steps):
        x = (w + np.float32(upd)).astype(np.float32)
        lo, hi = _bf16_neighbours(x)
        p = (x - lo) / (hi - lo)
        w = np.where(rng.random(trials) < p, hi, lo).astype(np.float32)
    return float(rtn), float(w.mean()), float(w.std())


# q22: Adam moments in bfloat16 and float16.
def adam_low_precision():
    b = torch.bfloat16
    return (float(torch.tensor(0.999, dtype=b)), float(torch.tensor(0.9, dtype=b)),
            float(torch.tensor(1e-8, dtype=torch.float16)), float(torch.tensor(1e-4, dtype=torch.float16) ** 2),
            float(torch.tensor(1e-8, dtype=b)))


# q23: float8 E4M3 with a delayed scale.
def fp8_scale(amax_hist=20.0, amax_now=60.0):
    mx = float(torch.finfo(torch.float8_e4m3fn).max)
    s = mx / amax_hist
    smallest = 2.0**-9  # smallest subnormal of E4M3
    lost_below = smallest / 2 / s
    over = amax_now * s
    x = torch.tensor([amax_now * s], dtype=torch.float32)
    return s, lost_below, over, float(x.clamp(-mx, mx).to(torch.float8_e4m3fn).float())


# q24: activations above float16's maximum.
def fp16_overflow(act=1.2e5):
    return float(torch.tensor(act).to(torch.float16)), float(torch.finfo(torch.float16).max)


# q25: matrix products whose inputs are rounded to 10 mantissa bits.
def round_mant(x, bits=10):
    x = np.asarray(x, np.float64)
    m, e = np.frexp(x)
    return np.ldexp(np.round(m * 2 ** (bits + 1)) / 2 ** (bits + 1), e)


def tf32_error(k=4096, n=200, seed=0):
    rng = np.random.default_rng(seed)
    a, b = rng.standard_normal((n, k)), rng.standard_normal((k, n))
    exact = a @ b
    approx = round_mant(a) @ round_mant(b)
    f32 = (a.astype(np.float32) @ b.astype(np.float32)).astype(np.float64)
    scale = np.sqrt((np.abs(a) ** 2) @ (np.abs(b) ** 2))
    return float(np.median(np.abs(approx - exact) / scale)), float(np.median(np.abs(f32 - exact) / scale))


# q26: tiled matrix-product traffic with no cache.
def gemm_traffic(m=8192, n=8192, k=8192, bm=128, bn=128, b=2):
    reads = b * (m * k * (n / bn) + k * n * (m / bm))
    writes = b * m * n
    flops = 2 * m * n * k
    return reads + writes, flops / PEAK, (reads + writes) / BW, bm * bn / (bm + bn)


# q27: dequantisation cost in a weight-only 4-bit kernel.
def dequant(m_tile=64, ops=3, tensor=PEAK, vector=60e12):
    t_tensor = 2 * m_tile / tensor
    t_vec = ops / vector
    return t_vec / t_tensor


# q28: padding buckets against recompilations.
def buckets(max_len=4096, kind="pow2", step=256):
    lens = np.arange(1, max_len + 1)
    if kind == "pow2":
        padded = 2 ** np.ceil(np.log2(lens)).astype(int)
    else:
        padded = np.ceil(lens / step).astype(int) * step
    return len(set(padded.tolist())), float(padded.sum() / lens.sum() - 1)


# q29: one transformer layer on the roofline.
def layer(tokens=32768, d=4096, seq=4096, heads=32, fused=True):
    hd = d // heads
    ops = {}

    def mm(name, m, k, n):
        ops[name] = (2 * m * k * n, 2 * (m * k + k * n + m * n))

    def elem(name, passes, flops_per=4):
        ops[name] = (flops_per * tokens * d, passes * 2 * tokens * d)

    seqs = tokens // seq
    elem("norm 1", 2)
    mm("QKV", tokens, d, 3 * d)
    att_flops = seqs * heads * 4 * seq * seq * hd / 2  # causal
    if fused:
        ops["attention"] = (att_flops, 2 * 4 * tokens * d)
    else:
        ops["attention"] = (att_flops, seqs * heads * seq * seq * 2 * 4 + 2 * 4 * tokens * d)
    mm("out proj", tokens, d, d)
    elem("residual 1", 3, 1)
    elem("norm 2", 2)
    mm("MLP up", tokens, d, 4 * d)
    ops["GELU"] = (8 * tokens * 4 * d, (0 if fused else 2) * 2 * tokens * 4 * d)
    mm("MLP down", tokens, 4 * d, d)
    elem("residual 2", 3, 1)
    if fused:  # norms and residuals fused: one read and one write for each pair
        for name in ("norm 1", "residual 1", "norm 2", "residual 2"):
            f, _ = ops[name]
            ops[name] = (f, 1 * 2 * tokens * d)
    times = {k: roof_time(f, b) for k, (f, b) in ops.items()}
    total = sum(times.values())
    useful = sum(f for k, (f, _) in ops.items() if k in ("QKV", "out proj", "MLP up", "MLP down", "attention"))
    return times, total, useful / (total * PEAK)


# q30: is a custom kernel worth it?
def custom_kernel(share=0.18, bw_now=0.6, bw_new=0.9, bytes_ratio=2 / 3, budget=2e6):
    new_share = share * (bw_now / bw_new) * bytes_ratio
    step = 1 - share + new_share
    return new_share, step, 1 / step - 1, budget * (1 - step)


def scores_roofline(heads=32, t=4096, d=128):
    """q3 at the roofline: the QK^T product reads Q and K and writes the scores, so its time is the larger of its
    compute and memory times; the softmax reads the scores and writes the probabilities."""
    s_bytes = heads * t * t * 2
    qk_bytes = heads * (2 * t * d * 2) + s_bytes
    qk = max(2 * heads * t * t * d / PEAK, qk_bytes / BW)
    return qk_bytes, qk, 2 * s_bytes / BW
