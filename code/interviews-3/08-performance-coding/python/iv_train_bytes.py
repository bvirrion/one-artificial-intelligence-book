def tensor_bytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


def training_bytes(model, opt):
    """Bytes of the training state that lives across steps: parameters,
    gradients and optimiser state. Adam creates its two moments lazily, on
    the first step, so measure after one."""
    params = list(model.parameters())
    grads = [p.grad for p in params if p.grad is not None]
    state = [v for s in opt.state.values() for v in s.values()
             if hasattr(v, "numel") and v.dim() > 0]  # skip the scalar step
    return {"params": tensor_bytes(params), "grads": tensor_bytes(grads),
            "optimiser": tensor_bytes(state)}


def adam_bytes_per_param(param=4, grad=4, master=0, moments=8):
    """fp32 Adam: 4 + 4 + 8 = 16. bf16 weights and gradients with fp32 master
    weights and moments: 2 + 2 + 4 + 8 = 16 as well."""
    return param + grad + master + moments
