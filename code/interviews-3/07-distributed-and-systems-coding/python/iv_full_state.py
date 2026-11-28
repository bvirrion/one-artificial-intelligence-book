import random

import numpy as np
import torch


def capture(model, opt, sched, step, data_gen):
    """Everything the next step depends on, including every random generator."""
    return {"model": model.state_dict(), "opt": opt.state_dict(),
            "sched": sched.state_dict(), "step": step,
            "torch": torch.get_rng_state(),  # dropout, and any torch.rand
            "numpy": np.random.get_state(),  # augmentation drawn with NumPy
            "python": random.getstate(),
            "data": data_gen.get_state()}  # the generator choosing the batches


def restore(state, model, opt, sched, data_gen):
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    sched.load_state_dict(state["sched"])
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    data_gen.set_state(state["data"])
    return state["step"]
