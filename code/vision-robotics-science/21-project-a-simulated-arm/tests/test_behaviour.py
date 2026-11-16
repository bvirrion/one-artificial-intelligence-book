"""The project's machinery without a trained policy: the starts, the inverse kinematics, the
picture, the intervals, the recording order the chunks depend on, and one controlled push."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import acceptance  # noqa: E402
import cell  # noqa: E402
import policy  # noqa: E402
from controller import Controller  # noqa: E402


def test_starts_keep_the_mark_away_from_the_block():
    for seed in cell.STARTS:
        s = cell.Start(seed)
        assert 0.75 <= s.block <= 1.25 and 0.6 <= s.mark <= 1.4
        assert abs(s.mark - s.block) > 0.1
    assert len(cell.STARTS) == 100


def test_inverse_kinematics_puts_the_hand_where_asked():
    c = cell.Cell(cell.Start(1000))
    arm = c.scene.arm
    for p in ([0.9, -0.2], [1.3, -0.15], [0.6, -0.3]):
        hand = arm.joints(cell.ik(arm, np.array(p)))[-1]
        assert np.allclose(hand, p, atol=1e-9)


def test_the_picture_shows_the_block_and_the_mark():
    c = cell.Cell(cell.Start(1000))
    image = np.asarray(cell.render(c)) / 255
    assert image.shape == (3, cell.SIZE, cell.SIZE)
    green = (image[1] > 0.6) & (image[0] < 0.3)                # the mark
    assert green.any()
    moved = np.asarray(cell.render(cell.Cell(cell.Start(1000), shift=0.04)))
    assert not np.allclose(image, moved)


def test_wilson_intervals():
    lo, hi = acceptance.wilson(100, 100)
    assert round(lo, 3) == 0.963 and round(hi, 9) == 1.0
    lo, hi = acceptance.wilson(45, 100)
    assert (round(lo, 2), round(hi, 2)) == (0.36, 0.55)


def test_paired_interval_of_identical_outcomes_is_zero():
    a = np.array([1, 0, 1, 1, 0] * 20)
    assert np.allclose(acceptance.paired(a, a), 0.0)
    lo, hi = acceptance.paired(np.ones(100), a)
    assert lo <= 0.4 <= hi


class _Fake:
    def __init__(self, i):
        self.i, self.t = i, 0

    def observe(self):
        return np.zeros((3, 4, 4)), np.full(4, float(self.t))

    def act(self, v):
        self.t += 1

    def success(self):
        return self.t >= 5 + self.i


def test_record_groups_rows_by_episode_in_time_order():
    cells = [_Fake(i) for i in range(3)]
    _, joints, labels, episodes = policy.record(
        cells, lambda live, obs: np.zeros((len(live), 2)),
        lambda live: np.array([[cells[i].t, i] for i in live], float))
    assert np.all(np.diff(episodes) >= 0)
    for i in range(3):
        mine = labels[episodes == i]
        assert np.all(np.diff(mine[:, 0]) == 1) and np.all(mine[:, 1] == i)
        assert len(mine) == 5 + i + policy.AFTER


def test_chunks_stay_inside_their_episode():
    actions = np.arange(10, dtype=np.float32).reshape(5, 2)
    out = policy.chunks(actions, np.array([0, 0, 0, 1, 1]))
    assert out.shape == (5, policy.HORIZON, 2)
    assert list(out[0, :, 0]) == [0, 2, 4] + [4] * (policy.HORIZON - 3)
    assert list(out[3, :, 0]) == [6, 8] + [8] * (policy.HORIZON - 2)


def test_the_controller_pushes_one_block_to_its_mark():
    c, ctl = cell.Cell(cell.Start(1000)), Controller(1)
    for _ in range(cell.STEPS):
        c.act(ctl.act(c.state()[None])[0])
    assert c.success()
