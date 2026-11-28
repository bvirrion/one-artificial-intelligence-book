"""What symbolic tracing passes through a function: Proxy objects, not tensors. The function
runs once, at trace time; its prints run then and never again."""
import torch
import torch.fx


def peek(x):
    print(f"  inside: type(x) is {type(x).__name__}, type(x.shape) is {type(x.shape).__name__}")
    y = x * 2
    print(f"  inside: type(x * 2) is {type(y).__name__}")
    return y.relu()


print("tracing:")
traced = torch.fx.symbolic_trace(peek)
print(traced.code.strip())
print("calling the traced module:", traced(torch.tensor([-1.0, 2.0])))
