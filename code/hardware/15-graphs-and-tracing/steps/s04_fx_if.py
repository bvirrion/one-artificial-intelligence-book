"""A branch on a tensor's value: symbolic tracing cannot choose a side,
since a Proxy has no value, and it stops. The same choice written as torch.where
traces."""
import torch
import torch.fx


def branch(x):
    if x.sum() > 0:
        return x * 2
    return x - 1


def where(x):
    return torch.where(x.sum() > 0, x * 2, x - 1)


if __name__ == "__main__":
    try:
        torch.fx.symbolic_trace(branch)
    except torch.fx.proxy.TraceError as error:
        print(f"{type(error).__name__}: {error}")
    traced = torch.fx.symbolic_trace(where)
    print("torch.where:", len(traced.graph.nodes), "nodes;",
          traced(torch.tensor([1.0, 2.0])), traced(torch.tensor([-1.0, -2.0])))
