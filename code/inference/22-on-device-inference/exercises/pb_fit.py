"""Problem: fitting a model into a device. Four model sizes, three imaginary devices (budgets and bandwidths are
invented, round numbers), a context of 4,096 and keys and values for a quarter of the heads in 16 bits. A token
reads every weight and the whole cache once, at an assumed half of the device's bandwidth."""
GIB = 2**30
MODELS = {"1B": (1.0e9, 16, 2048), "3B": (3.0e9, 28, 3072), "7B": (7.0e9, 32, 4096), "13B": (13e9, 40, 5120)}
DEVICES = {"A": (2, 25e9), "B": (4, 50e9), "C": (8, 100e9)}  # app budget (GiB), memory bandwidth (bytes/s)
CONTEXT, RUNTIME, EFFICIENCY, TARGET = 4096, 0.5 * GIB, 0.5, 15  # tokens; bytes; share; tokens a second


def need(params, layers, d, bits):  # bytes in memory, and bytes read per token
    kv = 2 * layers * d / 4 * 2 * CONTEXT
    return params * bits / 8 + kv + RUNTIME, params * bits / 8 + kv


for device, (budget, bandwidth) in DEVICES.items():
    print(f"device {device}: {budget} GiB, {bandwidth / 1e9:.0f} GB/s")
    for name, (params, layers, d) in MODELS.items():
        cells = []
        for bits in (8, 4, 3):
            memory, read = need(params, layers, d, bits)
            speed = EFFICIENCY * bandwidth / read
            ok = memory <= budget * GIB and speed >= TARGET
            cells.append(f"{bits}-bit {memory / GIB:5.2f} GiB {speed:5.1f}/s {'yes' if ok else 'no '}")
        print(f"  {name:4} " + "  ".join(cells))
laptop = 52_834_368 / 10.5e-3  # step 3: the width-512 file read once per token in about 10.5 ms, one core
print(f"one core of the laptop, from step 3: {laptop / 1e9:.1f} GB/s of weights a second")
