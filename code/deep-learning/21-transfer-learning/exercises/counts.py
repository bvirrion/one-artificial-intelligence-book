"""Exercise 1: how many numbers train at each stage of transfer, for the chapter's ResNet-8."""
from lab.nets import small_resnet

model = small_resnet(1, num_classes=5)
head = sum(p.numel() for p in model[-1].parameters())
last = sum(p.numel() for p in model[5].parameters())  # the last residual stage
total = sum(p.numel() for p in model.parameters())
buffers = sum(b.numel() for name, b in model.named_buffers() if "num_batches" not in name)
print(f"head only: {head}; last stage and head: {last + head}; everything: {total}")
print(f"as fractions: {head / total:.4f}, {(last + head) / total:.3f}, 1")
print(f"batch-norm running statistics (not parameters): {buffers}")
