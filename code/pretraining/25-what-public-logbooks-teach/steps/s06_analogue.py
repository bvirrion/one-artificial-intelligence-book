import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from lab.base_model import full_loss
from lab.corpus import batch, load_corpus
from lab.gpt import GPT, GPTConfig
from lab.run import param_groups
from lab.runlog import Watch
from lab.schedules import warmup_cosine

corpus = load_corpus("base")
STEPS, WARMUP, PEAK = 1000, 500, 0.128  # 16 times the recipe's peak, reached slowly: the rate climbs past what G3 takes


def start(seed):
    torch.manual_seed(seed)
    model = GPT(GPTConfig(corpus.tok.vocab_size, 64, 4, 2, 64))
    opt = torch.optim.AdamW(param_groups(model, 0.1), lr=PEAK)
    return {"model": model, "opt": opt, "data": torch.Generator().manual_seed(seed), "step": 0}


def save(state):
    kept = copy.deepcopy({"model": state["model"], "opt": state["opt"]})  # together, so the optimiser keeps its model
    return {**kept, "data": state["data"].get_state(), "step": state["step"]}


def load(saved):
    kept = copy.deepcopy({"model": saved["model"], "opt": saved["opt"]})
    return {**kept, "data": torch.Generator().set_state(saved["data"]), "step": saved["step"]}


def train(state, until, peak=PEAK, watch=None):
    """Train state to update `until` on the schedule with this peak; a checkpoint every 100 updates; the first alarm."""
    checkpoints, alarm, losses = {}, None, []
    for step in range(state["step"], until):
        lr = warmup_cosine(step, STEPS, WARMUP, peak, min_lr=peak * 0.1)
        for group in state["opt"].param_groups:
            group["lr"] = lr
        x, y = batch(corpus.train, 64, 16, state["data"])
        loss = F.cross_entropy(state["model"](x).flatten(0, 1), y.flatten())
        state["opt"].zero_grad()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(state["model"].parameters(), 1.0).item()
        state["opt"].step()
        losses.append(loss.item())
        raised = watch.check(step, loss=loss.item(), norm=norm) if watch else []
        alarm = alarm or (raised and (step, raised[0]))
        state["step"] = step + 1
        if state["step"] % 100 == 0:
            checkpoints[state["step"]] = save(state)
    return checkpoints, alarm, losses


def held_out(state):
    with torch.no_grad():
        return full_loss(state["model"].eval(), corpus.val)


curves = {}
for seed in (1, 2):
    state = start(seed)
    checkpoints, (when, what), carry = train(state, STEPS, watch=Watch(warmup=100))
    back = when // 100 * 100  # the last checkpoint before the first alarm
    print(f"seed {seed}: first alarm {what!r} at update {when}; held-out loss at the end of each run")
    runs = {"carry on": (state, carry)}
    if seed == 1:
        again = load(checkpoints[back])  # requeued unchanged: the same data in the same order
        runs[f"requeue from {back}"] = (again, carry[:back] + train(again, STEPS)[2])
    for name, at, peak in (("halve at 600", 600, PEAK / 2), (f"back to {back}, halve", back, PEAK / 2),
                           (f"back to {back - 100}, halve", back - 100, PEAK / 2),
                           (f"back to {back}, quarter", back, PEAK / 4)):
        resumed = load(checkpoints[at])  # the logbook's action is to go back to a checkpoint and lower the rate
        runs[name] = (resumed, carry[:at] + train(resumed, STEPS, peak=peak)[2])
    fresh = start(seed)
    runs["half the peak throughout"] = (fresh, train(fresh, STEPS, peak=PEAK / 2)[2])
    for name, (run, losses) in runs.items():
        print(f"  {name:26s}{held_out(run):8.4f}")
        curves[name] = curves.get(name) or [sorted(losses[k:k + 100])[50] for k in range(0, STEPS, 100)]
print("seed 1, median training loss of each 100 updates:")
for name, medians in curves.items():
    print(f"  {name:26s}" + "".join(f"{m:6.2f}" for m in medians))
