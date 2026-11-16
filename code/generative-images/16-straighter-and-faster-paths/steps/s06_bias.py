import torch
from lab.flowmatch import ode_sample
from lab.genmetrics import sliced_wasserstein
from s01_one_step import RING, flow
from s04_reflow import reflow


def sw(x, y):
    return sliced_wasserstein(x, y, torch.Generator().manual_seed(7))


if __name__ == "__main__":
    teacher = ode_sample(flow(), (20000, 2), torch.Generator().manual_seed(5), 100)
    data = RING.sample(20000, torch.Generator().manual_seed(99))
    print(f"the teacher itself:   SW to the data {sw(teacher, data):.3f}")
    for k in (1, 2):
        x = ode_sample(reflow(k), (20000, 2), torch.Generator().manual_seed(1), 100)
        print(f"reflow {k}, 100 steps: SW to the teacher {sw(x, teacher):.3f},"
              f" to the data {sw(x, data):.3f}")
    other = RING.sample(20000, torch.Generator().manual_seed(2))
    print(f"a second data sample: SW to the data {sw(other, data):.3f}")
