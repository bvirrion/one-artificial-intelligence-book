"""Measured data for chapter 8's charts: ms per token and validation loss of every configuration of the chapter, as
steps s02-s05, s10, s11 and s12 run them, each the best of three. Not run by tools/figdata.sh: its digits depend on the
machine and on its load."""
import os
import platform
import subprocess
import time
from pathlib import Path

import torch
from lab.base_model import base_model, base_report, full_loss
from lab.corpus import load_corpus
from lab.export import engine_dir, export_weights, link
from lab.kv import generate_cached
from lab.quant import quantised_copy, size_bytes

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
PROMPT = torch.tensor([[330, 428, 291, 259, 262, 109, 403, 434]])


@torch.no_grad()
def torch_ms(model, n, cached):
    best = float("inf")
    for _ in range(3):
        ids, start = PROMPT, time.perf_counter()
        if cached:
            generate_cached(model, ids, n, temperature=0)
        else:
            for _ in range(n):
                ids = torch.cat([ids, model(ids)[:, -1, :512].argmax(-1, keepdim=True)], dim=1)
        best = min(best, time.perf_counter() - start)
    return 1000 * best / n


def native_ms(build, weights):
    exe = engine_dir() / "bench_forward"
    subprocess.run(build + ["-o", str(exe)], check=True, cwd=HERE)
    out = subprocess.run([str(exe), str(engine_dir() / f"{weights}.oaiw")], capture_output=True, text=True, check=True,
                         cwd=HERE, env={**os.environ, "OAI_TIME": "1"}).stdout
    return float(out.split()[-4])


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    base, small = base_model()[0], base_model("small")[0]
    link(export_weights(base), "base.oaiw")
    link(export_weights(small), "small.oaiw")
    eight = quantised_copy(base, 8, axis=0)
    val, val8, val_small = base_report()["val"], full_loss(eight, load_corpus().val), base_report("small")["val"]
    mb, mb8, mb_small = 4 * 942_848 / 1e6, size_bytes(base, 8, axis=0) / 1e6, 4 * 171_264 / 1e6
    cpp = ["g++", "-std=c++20", "steps/s08_forward.cpp"]
    rows = [("PyTorch no cache", torch_ms(base, 120, False), val, mb),
            ("PyTorch KV cache", torch_ms(base, 120, True), val, mb),
            ("PyTorch 8-bit weights", torch_ms(eight, 120, True), val8, mb8),
            ("PyTorch SMALL", torch_ms(small, 56, True), val_small, mb_small)]
    for flags in ("-O2", "-O3", "-O3 -march=haswell", "-O3 -march=haswell -ffast-math"):
        rows.append((f"C++ {flags}", native_ms(cpp + flags.split(), "base"), val, mb))
    rows.append(("Rust -O", native_ms(["rustc", "--edition", "2021", "-O", "steps/s11_forward.rs"], "base"), val, mb))
    rows.append(("C++ fast SMALL", native_ms(cpp + "-O3 -march=haswell -ffast-math".split(), "small"), val_small,
                 mb_small))
    with (OUT / "measured_rows.csv").open("w") as f:
        f.write("index,name,ms,val,mb\n")
        for i, (name, ms, loss, size) in enumerate(rows):
            f.write(f"{i},{name},{ms:.4f},{loss:.4f},{size:.3f}\n")
    (OUT / "measured_rows.meta").write_text(
        f"machine {platform.processor() or platform.machine()}; one core by sched_setaffinity; torch "
        f"{torch.__version__}\n")


if __name__ == "__main__":
    main()
