"""Schedules and the chapter's bugs, on small runs, with mutants."""
import math
import warnings

import pytest
import torch
from lab.images import load_digits
from lab.nets import mlp
from lab.schedules import warmup_cosine
from torch import nn
from torch.nn import functional as F


def cosine(step, lr=0.1, total=1570):
    return 0.5 * lr * (1 + math.cos(math.pi * step / total))


def test_cosine_by_hand_matches_torch_and_a_shifted_mutant_does_not():
    opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
    ours, shifted = 0.0, 0.0
    for step in range(100):
        ours = max(ours, abs(opt.param_groups[0]["lr"] - cosine(step, total=100)))
        shifted = max(shifted, abs(opt.param_groups[0]["lr"] - cosine(step + 1, total=100)))
        opt.step()
        scheduler.step()
    assert ours < 1e-12 and shifted > 1e-3


def test_warmup_cosine_shape():
    rates = [warmup_cosine(step, 100, 10, 1.0) for step in range(100)]
    assert rates[0] == pytest.approx(0.1) and rates[9] == pytest.approx(1.0) and rates[10] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(rates[10:], rates[11:], strict=False))
    assert warmup_cosine(100, 100, 10, 1.0, min_lr=0.1) == pytest.approx(0.1)
    assert warmup_cosine(5000, 100, 10, 1.0) == 0.0


def test_cosine_area_is_lr_times_steps_plus_one_over_two():
    assert sum(cosine(step) for step in range(1570)) == pytest.approx(0.1 * 1571 / 2)


def test_per_batch_bug_reaches_zero_at_step_ten():
    used = [warmup_cosine(step, 10, 1, 0.1) for step in range(1570)]
    intended = [warmup_cosine(step // 157, 10, 1, 0.1) for step in range(1570)]
    assert used[10] == 0.0 and intended[10] == pytest.approx(0.1)
    assert sum(used) == pytest.approx(0.6) and sum(intended) == pytest.approx(94.2)


def lr_trace(scheduler_first=False, call_step=True, steps=20):
    model = nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: warmup_cosine(step, steps, 5, 1.0))
    used = []
    opt.register_step_pre_hook(lambda optimizer, args, kwargs: used.append(optimizer.param_groups[0]["lr"]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(steps):
            model(torch.randn(8, 4)).sum().backward()
            if call_step and scheduler_first:
                scheduler.step()
            opt.step()
            if call_step and not scheduler_first:
                scheduler.step()
    return used, [str(w.message) for w in caught]


def test_order_and_forgotten_step_are_caught_by_the_hook():
    plan = [warmup_cosine(step, 20, 5, 0.1) for step in range(20)]
    used, caught = lr_trace()
    assert used == pytest.approx(plan) and not any("lr_scheduler.step()" in m for m in caught)
    used, caught = lr_trace(scheduler_first=True)
    assert used[0] == pytest.approx(plan[1]) and any("before `optimizer.step()`" in m for m in caught)
    used, _ = lr_trace(call_step=False)
    assert used == pytest.approx([plan[0]] * 20)


def test_resume_needs_both_states():
    model = nn.Linear(4, 2)

    def make():
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        return opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda step: warmup_cosine(step, 100, 10, 1.0))

    opt, scheduler = make()
    for _ in range(30):
        opt.step()
        scheduler.step()
    want, saved, saved_opt = opt.param_groups[0]["lr"], scheduler.state_dict(), opt.state_dict()
    opt, scheduler = make()
    scheduler.load_state_dict(saved)
    assert opt.param_groups[0]["lr"] != pytest.approx(want)
    opt, scheduler = make()
    opt.load_state_dict(saved_opt)
    scheduler.load_state_dict(saved)
    assert opt.param_groups[0]["lr"] == pytest.approx(want)


def train_digits(lr_at, steps=150):
    train_x, train_y, test_x, test_y = load_digits()
    x, tx = train_x.flatten(1), test_x.flatten(1)
    torch.manual_seed(0)
    model = mlp((64, 32, 10))
    opt = torch.optim.SGD(model.parameters(), lr=0.0, momentum=0.9)
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step)
        batch = torch.randint(0, len(x), (64,))
        loss = F.cross_entropy(model(x[batch]), train_y[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return (model(tx).argmax(1) == test_y).float().mean().item()


def test_a_schedule_that_hits_zero_early_stops_learning():
    good = train_digits(lambda step: warmup_cosine(step, 150, 10, 0.05))
    bug = train_digits(lambda step: warmup_cosine(step, 3, 1, 0.05))
    assert good > 0.85 and bug < good - 0.2


def test_sgdr_cycles_sized_to_fit_end_at_zero_and_whole_cycles_do_not():
    def sgdr(step, first):
        length = first
        while step >= length:
            step, length = step - length, 2 * length
        return 0.05 * (1 + math.cos(math.pi * step / length))

    assert sgdr(1569, 1570 / 7) < 1e-4
    assert sgdr(1568, 224) == pytest.approx(0.1) and sgdr(1569, 224) > 0.099
    assert sgdr(1099, 157) == pytest.approx(0.1)
