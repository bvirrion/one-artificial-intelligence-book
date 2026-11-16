import torch
from lab.flowmatch import ode_sample
from s01_one_step import flow, quality
from s04_reflow import reflow
from s07_minibatch_ot import ot_flow
from s08_cd import cd, sample
from s09_ct import ct

FM, PAIRS = 3000 * 512, 10000 * 100  # training calls of one flow; calls to draw reflow pairs


def ode(model):
    return lambda noise, steps: ode_sample(model, None, None, steps, x_init=noise)


def jumps(model):
    return lambda noise, steps: sample(model, noise, steps)


if __name__ == "__main__":
    methods = [("flow", ode(flow()), FM), ("reflow 1", ode(reflow(1)), 2 * FM + PAIRS),
               ("reflow 2", ode(reflow(2)), 3 * FM + 2 * PAIRS),
               ("minibatch OT", ode(ot_flow()), FM),
               ("consistency distillation", jumps(cd()), FM + 3 * FM),
               ("consistency training", jumps(ct()), 2 * FM)]
    noise = torch.randn(20000, 2, generator=torch.Generator().manual_seed(1))
    for name, draw, calls in methods:
        print(f"{name}: {calls / 1e6:.2f} M training calls")
        for steps in (1, 2):
            print(f"  {steps} step{'s' if steps > 1 else ' '}: {quality(draw(noise, steps))}")
