import torch

batch = torch.arange(24.0).reshape(1, 3, 2, 4)
moved = batch.permute(0, 2, 3, 1)
print("batch contiguous:", batch.is_contiguous(), batch.stride())
print("moved contiguous:", moved.is_contiguous(), moved.stride())
print("reshape works, and copies:", moved.reshape(1, -1).shape, moved.reshape(1, -1).storage_offset())
print("contiguous().view works:", moved.contiguous().view(1, -1).shape)
print("shares with batch:", moved.contiguous().untyped_storage().data_ptr() == batch.untyped_storage().data_ptr())
moved.view(1, -1)
