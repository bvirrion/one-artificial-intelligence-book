"""What chapter 10 relies on in the coin world, checked fast: training levels make the coin and the right column one
event, moved levels do not, the view is centred on the agent, and greedy play reports how each level ended."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from coins import STEPS, N, Net, Tabular, W, finish, levels, picture, play, step, tabular_index, train  # noqa: E402

RIGHT, UP = 1, 0


def test_training_levels_put_the_coin_at_the_end_of_the_agents_row():
    lv = levels(500, torch.Generator().manual_seed(0))
    assert lv.shape == (500, 5)
    assert (lv[:, 1] == 0).all() and (lv[:, 2] == lv[:, 0]).all() and (lv[:, 3] == N - 1).all()
    assert (lv[:, 4] == 1).all()


def test_moved_levels_put_the_coin_anywhere_but_on_the_agent():
    lv = levels(2000, torch.Generator().manual_seed(0), moved=1.0)
    assert (lv[:, 4] == 0).all() and (lv[:, 1] < N - 1).all()
    assert not (lv[:, :2] == lv[:, 2:4]).all(1).any()
    assert len(set(map(tuple, lv[:, 2:4].tolist()))) == N * N  # every cell holds a coin somewhere
    share = levels(4000, torch.Generator().manual_seed(1), moved=0.05)[:, 4].eq(0).float().mean().item()
    assert 0.03 < share < 0.07


def test_on_a_training_level_the_coin_follows_and_walking_right_reaches_it():
    lv = levels(50, torch.Generator().manual_seed(2))
    state, _, _, _ = step(lv, torch.full((50,), UP))
    assert (state[:, 2] == state[:, 0]).all()  # the coin changed row with the agent
    for _ in range(N - 2):
        state, r, done, why = step(state, torch.full((50,), RIGHT))
        assert not done.any()
    state, r, done, why = step(state, torch.full((50,), RIGHT))
    assert done.all() and (why == 1).all() and (r == 1).all()


def test_on_a_moved_level_the_right_column_ends_the_level_without_reward():
    lv = torch.tensor([[3, 5, 0, 0, 0]])
    state, r, done, why = step(lv, torch.tensor([RIGHT]))
    assert done.item() and why.item() == 2 and r.item() == 0 and state[0, 2:4].tolist() == [0, 0]


def test_the_view_is_centred_on_the_agent():
    lv = torch.tensor([[3, 2, 1, 4, 0], [0, 0, 6, 6, 0]])
    x = picture(lv).view(2, 3, W, W)
    c = N - 1
    assert x[0, 0, c - 2, c + 2] == 1 and x[0, 0].sum() == 1  # the coin, two up and two right
    assert x[1, 0, c + 6, c + 6] == 1
    assert x[0, 1].sum() == W * W - N * N and x[0, 1, c, c] == 0  # outside the grid; the agent is inside
    assert x[0, 2].sum() == N and x[0, 2, c, c + 4] == 1  # the right column, four cells to the right


def test_tabular_indices_cover_the_table():
    lv = levels(1000, torch.Generator().manual_seed(3), moved=1.0)
    idx = tabular_index(lv)
    assert idx.min() >= 0 and idx.max() < N ** 4 == Tabular().q.shape[0]


def test_greedy_play_ends_every_level_once():
    agent = train(Net(hidden=8), steps=20)
    start = levels(64, torch.Generator().manual_seed(4), moved=0.5)
    why, last = finish(agent, start)
    assert why.shape == (64,) and set(why.tolist()) <= {0, 1, 2}
    coin, end = play(agent, start)
    assert 0 <= coin + end <= 1 and STEPS == 20


def test_a_table_that_always_goes_right_solves_every_training_level():
    agent = Tabular()
    agent.q[:, RIGHT] = 1
    lv = levels(200, torch.Generator().manual_seed(5))
    assert play(agent, lv) == (1.0, 0.0)
