from lab.base_model import base_model
from lab.quant import fake_quantise

model, tok = base_model()
w = model.blocks[3].feed_forward[2].weight.detach()  # the matrix with the widest range relative to its spread
print(f"largest |w| {w.abs().max():.3f} = {w.abs().max() / w.std():.1f} standard deviations")


def report(name, approx):
    used = len(approx.unique())
    print(f"{name:28s} levels used {used:3d}, relative error {(approx - w).norm() / w.norm():.4f}")


report("per tensor, 4 bits", fake_quantise(w, 4))
clip = w.abs().quantile(0.999).item()
report("clipped at 99.9%, 4 bits", fake_quantise(w.clamp(-clip, clip), 4))
report("per row, 4 bits", fake_quantise(w, 4, axis=0))
