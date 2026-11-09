import torch

x = torch.zeros(1_000_000)
s = x[10:20]
print("x shape", x.shape, " nbytes", x.nbytes, " storage", x.untyped_storage().nbytes())
print("s shape", s.shape, " nbytes", s.nbytes, " storage", s.untyped_storage().nbytes())
print("s offset", s.storage_offset(), " stride", s.stride())
print("same storage:", s.untyped_storage().data_ptr() == x.untyped_storage().data_ptr())

m = torch.arange(12.0).reshape(3, 4)
t = m.T
print("m  ", m.shape, "stride", m.stride(), " contiguous", m.is_contiguous())
print("m.T", t.shape, "stride", t.stride(), " contiguous", t.is_contiguous())
