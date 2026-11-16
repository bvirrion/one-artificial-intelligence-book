"""lab/arm_contact.py against known answers: a resting block stays put while the hand
holds still, a block sent across the table stops where Coulomb's law says, the hand reaches a target off the table, a strike moves the block forward in both
contact models, a bad model name is refused, and the image carries the block and target."""
import numpy as np
import pytest
from lab.arm import PlanarArm
from lab.arm_contact import DEFAULT_Q, PushScene, reach_torque


def hold(scene, target, seconds):
    for _ in range(int(round(seconds / scene.dt))):
        scene.step(reach_torque(scene.arm, scene.q, scene.qd, target))
    return scene


def test_default_pose_is_above_the_table():
    scene = PushScene()
    hand = scene.hand()
    assert np.allclose(hand, PlanarArm(damping=0.5).fk(DEFAULT_Q))
    assert hand[1] > scene.table_y + scene.hand_radius
    assert scene.observe().shape == (8,)


def test_block_at_rest_stays_put_while_the_hand_holds_still():
    scene = hold(PushScene(), (0.7, -0.35), 1.0)
    assert scene.block_x == 1.0 and scene.block_v == 0.0
    assert np.linalg.norm(scene.hand() - [0.7, -0.35]) < 0.01


@pytest.mark.parametrize("contact", ["impulse", "penalty"])
def test_a_sliding_block_stops_where_coulomb_says(contact):
    scene = PushScene(contact=contact)
    scene.reset(block_x=1.0)
    scene.block_v = 1.0
    hold(scene, (0.7, -0.35), 1.0)
    expected = 1.0 / (2 * scene.mu * scene.gravity)
    assert abs(scene.block_x - 1.0 - expected) < 0.005
    assert abs(scene.block_v) < (1e-12 if contact == "impulse" else 0.02)


@pytest.mark.parametrize("contact", ["impulse", "penalty"])
def test_a_strike_pushes_the_block_forward(contact):
    scene = PushScene(contact=contact)
    for k in range(300):
        t = k * scene.dt
        x = 0.8 + (t - 1.0) if 1.0 <= t < 1.3 else 0.8
        scene.step(reach_torque(scene.arm, scene.q, scene.qd, (x, scene.table_y + 0.05)))
    assert 1.03 < scene.block_x < 1.1
    assert scene.time == pytest.approx(3.0)


def test_unknown_contact_model_is_refused():
    with pytest.raises(ValueError):
        PushScene(contact="magic")


def test_render_shows_block_and_target():
    scene = PushScene()
    image = scene.render(size=64, target=0.4)
    assert image.shape == (3, 64, 64) and image.dtype == np.float32
    pixels = image.transpose(1, 2, 0).reshape(-1, 3)
    assert np.isclose(pixels, [0.95, 0.6, 0.15]).all(1).any()
    assert np.isclose(pixels, [0.2, 0.7, 0.3]).all(1).any()
    assert np.isclose(pixels, [0.55, 0.4, 0.25]).all(1).any()
