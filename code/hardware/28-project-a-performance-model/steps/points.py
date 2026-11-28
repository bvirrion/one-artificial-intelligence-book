"""Sixteen published training configurations from three papers, each with its ledger row,
split into a development set and a test set before any prediction. X is the published
throughput in TFLOP/s a GPU, each paper counting FLOPs its own way (`recompute`)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Point:
    name: str
    paper: str    # its ledger row
    part: str
    layers: int
    h: int        # hidden size
    V: int        # vocabulary
    s: int        # sequence length
    B: int        # sequences in a global batch
    t: int        # tensor-parallel ranks
    p: int        # pipeline stages
    n: int        # GPUs
    X: float      # published TFLOP/s a GPU
    recompute: bool  # the published FLOPs include activation recomputation
    cp: int = 1   # context-parallel ranks

    @property
    def d(self):  # data-parallel ranks
        return self.n // (self.t * self.p * self.cp)


def megatron(name, h, layers, t, p, n, B, X):  # Table 1 of Narayanan et al. 2021
    return Point(name, "F1", "A100", layers, h, 51200, 2048, B, t, p, n, X, True)


MEGATRON = [  # name, h, layers, t, p, GPUs, batch, TFLOP/s
    ("1.7B", 2304, 24, 1, 1, 32, 512, 137), ("3.6B", 3072, 30, 2, 1, 64, 512, 138),
    ("7.5B", 4096, 36, 4, 1, 128, 512, 142), ("18B", 6144, 40, 8, 1, 256, 1024, 135),
    ("39B", 8192, 48, 8, 2, 512, 1536, 138), ("76B", 10240, 60, 8, 4, 1024, 1792, 140),
    ("146B", 12288, 80, 8, 8, 1536, 2304, 148), ("310B", 16384, 96, 8, 16, 1920, 2160, 155),
    ("530B", 20480, 105, 8, 35, 2520, 2520, 163), ("1T", 25600, 128, 8, 64, 3072, 3072, 163)]
MTNLG = [(2240, 126), (2800, 121), (3360, 113)]  # GPUs, TFLOP/s; batch 1920, t 8, p 35
LLAMA = [(8192, 8192, 2048, 430, 1), (16384, 8192, 2048, 400, 1),  # GPUs, s, B, X, CP ranks
         (16384, 131072, 128, 380, 16)]
POINTS = [megatron(*row) for row in MEGATRON]
POINTS += [Point(f"MT-NLG 530B, {n:,}", "F2", "A100", 105, 20480, 51200, 2048, 1920, 8, 35,
                 n, X, True) for n, X in MTNLG]
POINTS += [Point(f"Llama 405B, {n:,}{' CP' if cp > 1 else ''}", "F3", "H100", 126, 16384,
                 128000, s, B, 8, 16, n, X, False, cp) for n, s, B, X, cp in LLAMA]
# Chosen before any prediction: every other row of Narayanan's table; the two other
# papers whole.
DEV = {"1.7B", "7.5B", "39B", "146B", "530B"}
dev = [x for x in POINTS if x.name in DEV]
test = [x for x in POINTS if x.name not in DEV]
