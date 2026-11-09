"""lab.checkpoint: a save and load between two processes' worth of objects is exact, and each part left out fails."""
import pytest
import torch
import torch.nn.functional as F
from lab.checkpoint import TrainState, load, restart_test, save
from lab.gpt import GPT, GPTConfig

DATA = torch.randint(0, 32, (4_000,), generator=torch.Generator().manual_seed(0))


def build(config):
    torch.manual_seed(1)
    model = GPT(GPTConfig(32, d=config["d"], heads=2, layers=1, block_size=8))
    return TrainState(model, torch.optim.AdamW(model.parameters(), lr=1e-2), torch.Generator().manual_seed(1),
                      0, dict(config))


def train(state, last):
    while state.step < last:
        starts = torch.randint(len(DATA) - 9, (4,), generator=state.data)
        x = torch.stack([DATA[s:s + 8] for s in starts])
        y = torch.stack([DATA[s + 1:s + 9] for s in starts])
        loss = F.cross_entropy(state.model(x).flatten(0, 1), y.flatten())
        state.optimizer.zero_grad()
        loss.backward()
        state.optimizer.step()
        state.step += 1


def make_run(tmp_path, spoil=None):
    def run_fn(stop=None):
        state = build({"d": 16})
        if stop is None:
            train(state, 20)
            return state.model
        train(state, stop)
        save(tmp_path / "ckpt.pt", state)
        state = load(tmp_path / "ckpt.pt", build({"d": 16}))
        if spoil:
            spoil(state)
        train(state, 20)
        return state.model
    return run_fn


def test_restart_test_passes_and_each_missing_part_fails(tmp_path):
    assert restart_test(make_run(tmp_path), 7)

    def fresh_optimizer(s):
        s.optimizer = torch.optim.AdamW(s.model.parameters(), lr=1e-2)

    def fresh_data(s):
        s.data = torch.Generator().manual_seed(1)

    def step_zero(s):
        s.step = 0

    def fresh_model(s):
        s.model.load_state_dict(build({"d": 16}).model.state_dict())

    for spoil in (fresh_optimizer, fresh_data, step_zero, fresh_model):
        assert not restart_test(make_run(tmp_path, spoil), 7), spoil.__name__


def test_load_refuses_another_configuration_and_names_it(tmp_path):
    save(tmp_path / "ckpt.pt", build({"d": 16, "lr": 0.01}))
    with pytest.raises(ValueError, match="d: 16 -> 24"):
        load(tmp_path / "ckpt.pt", build({"d": 24, "lr": 0.01}))
