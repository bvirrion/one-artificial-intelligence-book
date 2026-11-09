import time
import warnings

import torch

torch.set_num_threads(1)
warnings.simplefilter("ignore")  # the deprecation warnings, printed once in the previous step
Dynamic = torch.ao.nn.quantized.dynamic.Linear


def us_per_call(layer, x, calls=2_000):
    """Best of five runs of calls calls, in microseconds per call."""
    best = float("inf")
    with torch.no_grad():
        for _ in range(5):
            start = time.perf_counter()
            for _ in range(calls):
                layer(x)
            best = min(best, (time.perf_counter() - start) / calls)
    return 1e6 * best


torch.manual_seed(0)
print("layer          rows  float32 us  int8 us  ratio")
shapes = [(128, 512, 1, 2_000), (128, 512, 128, 200), (4096, 4096, 1, 100), (4096, 4096, 128, 10)]  # last: calls
for d_in, d_out, rows, calls in shapes:
    float_layer = torch.nn.Linear(d_in, d_out)
    int8_layer = Dynamic(d_in, d_out)
    int8_layer.set_weight_bias(torch.quantize_per_tensor(float_layer.weight.detach(), 0.01, 0, torch.qint8),
                               float_layer.bias.detach())
    x = torch.randn(rows, d_in)
    f, q = us_per_call(float_layer, x, calls), us_per_call(int8_layer, x, calls)
    print(f"{d_in:4d} x {d_out:4d}  {rows:4d}  {f:10.1f}  {q:7.1f}  {q / f:5.2f}")
