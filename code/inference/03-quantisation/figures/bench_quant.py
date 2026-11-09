"""Measured data for chapter 3's format chart: size, loss and ms per token of BASE in float32, rounded to 8 and 4
bits per row but stored as floats (lab.quant; the size is what size_bytes says they would take), and in torch's
dynamic int8. Not run by tools/figdata.sh, as its digits depend on the machine and on its load."""
import os
import platform
import time
import warnings
from pathlib import Path

import torch
from lab.base_model import base_model, full_loss
from lab.corpus import load_corpus
from lab.kv import generate_cached
from lab.quant import quantised_copy, size_bytes

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name


def ms_per_token(m, ids, n=100, repeats=7):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        generate_cached(m, ids, n, temperature=0)
        times.append(1000 * (time.perf_counter() - start) / n)
    return sorted(times)[repeats // 2]


def weight_bytes(m):
    """Bytes of every parameter and packed weight the model holds, as torch stores them."""
    total = sum(p.numel() * p.element_size() for p in m.parameters())
    for module in m.modules():
        if isinstance(module, torch.ao.nn.quantized.dynamic.Linear):
            weight, bias = module._weight_bias()
            total += weight.numel() * weight.element_size() + (bias.numel() * 4 if bias is not None else 0)
    return total


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    model, tok = base_model()
    val = load_corpus("base").val[:65_537]
    ids = torch.tensor([tok.encode("The old house stood at the end of the")])
    dynamic = torch.ao.quantization.quantize_dynamic(base_model()[0], {torch.nn.Linear}, dtype=torch.qint8)
    formats = [("float32", model, weight_bytes(model)),
               ("8-bit rounded", quantised_copy(model, 8, axis=0), size_bytes(model, 8, axis=0)),
               ("4-bit rounded", quantised_copy(model, 4, axis=0), size_bytes(model, 4, axis=0)),
               ("int8 dynamic", dynamic, weight_bytes(dynamic))]
    with (OUT / "measured_formats.csv").open("w") as f:
        f.write("format,megabytes,loss,ms_per_token\n")
        for name, m, size in formats:
            with torch.no_grad():
                loss = full_loss(m, val)
            f.write(f"{name},{size / 1e6:.3f},{loss:.4f},{ms_per_token(m, ids):.3f}\n")
    (OUT / "measured_formats.meta").write_text(
        f"machine {platform.processor() or platform.machine()}; one core by sched_setaffinity; "
        f"torch {torch.__version__}\n",
        encoding="utf8")


if __name__ == "__main__":
    main()
