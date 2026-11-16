import torch
from lab.checkpoint import TrainState, load, restart_test, save
from lab.ddp import digest
from lab.diffusion import diffusion_loss
from lab.gentrain import EMA
from lab.runcache import cache_dir
from s01_ema import SCHEDULE
from s07_ddp import DATA, network

STEPS, CONFIG = 60, {"lr": 1e-3, "batch": 32, "ema_decay": 0.99}


def build(keep_ema):
    model = network()
    ema = EMA(model, CONFIG["ema_decay"])
    both = torch.nn.ModuleDict({"model": model, "ema": ema.model})
    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"])
    state = TrainState(both if keep_ema else model, opt, torch.Generator().manual_seed(0),
                       config=CONFIG)
    return state, model, ema, both


def run(stop=None, keep_ema=True):
    """Train STEPS steps; with stop, save after update `stop` and finish in a new state."""
    state, model, ema, both = build(keep_ema)
    path = cache_dir() / "gi25-checkpoint.pt"
    while state.step < STEPS:
        idx = torch.randint(len(DATA), (CONFIG["batch"],), generator=state.data)
        loss = diffusion_loss(model, SCHEDULE, DATA[idx], state.data, target="v")
        state.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        state.optimizer.step()
        ema.update(model)
        state.step += 1
        if state.step == stop:
            save(path, state)
            state, model, ema, both = build(keep_ema)
            load(path, state)
    return both


if __name__ == "__main__":
    print(f"weights and EMA saved together: restart exact {restart_test(run, 30)}")
    full, resumed = run(), run(30, keep_ema=False)
    for part in ("model", "ema"):
        same = digest(full[part]) == digest(resumed[part])
        pairs = zip(full[part].state_dict().values(), resumed[part].state_dict().values(),
                    strict=True)
        gap = max(float((a - b).abs().max()) for a, b in pairs)
        print(f"EMA not saved, {part:5}: same bits {same!s:5}, largest difference {gap:.1e}")
