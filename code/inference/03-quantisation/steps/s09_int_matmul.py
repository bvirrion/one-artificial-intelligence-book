import torch
from lab.base_model import base_model
from lab.quant import quantise_tensor

model, tok = base_model()
layer = model.blocks[0].feed_forward[0]  # 128 in, 512 out
ids = torch.tensor([tok.encode("The old house stood at the end of the lane.")])
block = model.blocks[0]
with torch.no_grad():  # the layer's real input at the last position: block 0 up to its feed-forward
    h = model.token(ids) + model.position(torch.arange(ids.shape[1]))
    x = block.norm2(h + block.attention(block.norm1(h)))[0, -1]

w_int, w_scale, _ = quantise_tensor(layer.weight.detach(), 8, axis=0)  # int8 per output row, scales (512, 1)
x_int, x_scale, _ = quantise_tensor(x, 8)  # int8, one scale for the whole vector
acc = w_int.long() @ x_int.long()  # integers only: 128 products of two int8 per output, summed
y_int = acc * (w_scale[:, 0] * x_scale) + layer.bias.detach()  # one float multiply per output, then the bias
y = layer(x).detach()

print(f"inputs: weights {w_int.min()}..{w_int.max()}, activations {x_int.min()}..{x_int.max()}")
print(f"accumulator: largest |sum| {acc.abs().max():,} (int16 holds 32,767; int32 2,147,483,647)")
print(f"largest product sum possible: 128 x 127 x 127 = {128 * 127 * 127:,}")
print(f"output: largest |y| {y.abs().max():.4f}, largest error {(y_int - y).abs().max():.4f}, "
      f"relative error {(y_int - y).norm() / y.norm():.4f}")
