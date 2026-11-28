"""BASE with the three lines of each attention replaced by s09's kernel: the loss on 8
validation windows of 128 tokens and the gradients of one backward pass, against lab.gpt's;
then the same model with the 1/d mutant. Under the interpreter, never timed."""
import torch
import torch.nn.functional as F
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.trainer import windows
from mutants import mutant
from s09_backward import FlashAttention

torch.set_num_threads(1)


def kernel_forward(self, x, attn):              # lab.gpt's forward, its three lines replaced
    B, T, d = x.shape
    q, k, v = (self.split(f(x)).reshape(B * self.heads, T, self.head_d)
               for f in (self.query, self.key, self.value))
    mixed = attn(q, k, v).view(B, self.heads, T, self.head_d)
    return self.out(mixed.transpose(1, 2).reshape(B, T, d))


def with_kernel(attn):
    model, _ = base_model("base")
    for block in model.blocks:
        a = block.attention
        a.forward = lambda x, a=a: kernel_forward(a, x, attn)
    return model


def loss_and_grads(model, x, y):
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    return loss.item(), torch.autograd.grad(loss, list(model.parameters()))


x, y = windows(load_corpus().val, torch.arange(8) * 128, 128)
ref_loss, ref_grads = loss_and_grads(base_model("base")[0], x, y)
loss, grads = loss_and_grads(with_kernel(FlashAttention.apply), x, y)
worst = max((a - b).abs().max().item() for a, b in zip(grads, ref_grads, strict=True))
print(f"lab.gpt: loss {ref_loss:.6f} on 8 windows of 128 tokens")
print(f"kernel : loss {loss:.6f}, difference {abs(loss - ref_loss):.1e};"
      f" largest gradient difference {worst:.1e}")
wrong = mutant("scale 1/d")
bad = with_kernel(lambda q, k, v: wrong(q, k, v, torch.empty_like(q)))
with torch.no_grad():
    bad_loss = F.cross_entropy(bad(x).flatten(0, 1), y.flatten()).item()
print(f"1/d    : loss {bad_loss:.6f}, {bad_loss - ref_loss:+.3f} nats a token")
