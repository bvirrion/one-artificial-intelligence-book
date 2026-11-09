import torch

print(f"{'dtype':16s}{'bytes':>6s}{'smallest':>11s}{'largest':>11s}")
for dtype in (torch.uint8, torch.int16, torch.int32, torch.int64):
    i = torch.iinfo(dtype)
    print(f"{str(dtype):16s}{i.bits // 8:6d}{i.min:11.3g}{i.max:11.3g}")
for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
    f = torch.finfo(dtype)
    print(f"{str(dtype):16s}{f.bits // 8:6d}{f.min:11.3g}{f.max:11.3g}  eps {f.eps:.2e}")
print("bool bytes", torch.zeros(1, dtype=torch.bool).nbytes)
