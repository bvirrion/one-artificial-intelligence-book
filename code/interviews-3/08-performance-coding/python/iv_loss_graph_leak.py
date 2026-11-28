import torch


def train(model, opt, batches, loss_fn):
    """A plain loop that also reports the mean loss. The running total adds
    loss.item(), a Python float: adding the tensor itself would chain every
    step's graph to the total and keep all of them alive."""
    total = 0.0
    for x, y in batches:
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        total += loss.item()  # .detach() also works and avoids a sync on a GPU
    return total / len(batches)


def graph_nodes(t):
    """Autograd nodes reachable from a tensor's grad_fn: what it keeps alive."""
    seen, todo = set(), [t.grad_fn] if torch.is_tensor(t) and t.grad_fn else []
    while todo:
        f = todo.pop()
        if f is not None and f not in seen:
            seen.add(f)
            todo += [g for g, _ in f.next_functions]
    return len(seen)
