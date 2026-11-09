import hashlib
from dataclasses import replace

from lab.base_model import BASE
from lab.export import engine_dir, export_weights, latency_model

MIB = 2**20


def budget(params, layers, d, context, bits=32, kv_bits=32):  # bytes of weights, of KV
    return params * bits / 8, 2 * layers * d * context * kv_bits / 8


def aligned_copy(path, name):  # arrays at byte 30; with 2 bytes more, at 32: aligned
    data = path.read_bytes()[:-32]
    data = data[:30] + b"\0\0" + data[30:]
    out = engine_dir() / f"inf22-{name}.oaiw"
    out.write_bytes(data + hashlib.sha256(data).digest())
    return out


if __name__ == "__main__":
    wide = latency_model(replace(BASE, d=512))  # untrained: its bytes matter, not its answers
    aligned_copy(engine_dir() / "base.oaiw", "base")
    aligned_copy(export_weights(wide), "width512")
    print("model                     weights      keys and values      total")
    rows = [("BASE, 32-bit", 942_848, 4, 128, 128, 32, 32),
            ("width 512, 32-bit", 13_208_576, 4, 512, 128, 32, 32),
            ("6.7B, 16-bit, 4,096", 6.7e9, 32, 4096, 4096, 16, 16),
            ("6.7B, 4-bit, 4,096", 6.7e9, 32, 4096, 4096, 4, 16),
            ("6.7B, 4-bit, 4,096, KV 8", 6.7e9, 32, 4096, 4096, 4, 8)]
    for name, params, layers, d, context, bits, kv_bits in rows:
        w, kv = budget(params, layers, d, context, bits, kv_bits)
        unit, scale = ("MiB", MIB) if params < 1e9 else ("GiB", 2**30)
        print(f"{name:24} {w / scale:9.2f} {unit} {kv / scale:12.2f} {unit}"
              f" {(w + kv) / scale:9.2f} {unit}")
