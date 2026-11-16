"""What the chapter claims, on small cases with known answers; no trained model is needed."""
import pytest
import torch
from lab import clips, longvideo


def test_data_does_not_flicker_and_dimming_flickers_by_a_fifth_of_c_plus_one():
    video = longvideo.bouncing_squares(8, seed=1, frames=16)[0]
    assert longvideo.flicker(video).abs().max() < 1e-6
    dimmed = video.clone()
    dimmed[:, 1::2] = (dimmed[:, 1::2] + 1) * 0.8 - 1
    colour = longvideo.object_colour(video)[:, 0]  # (B, 3) in [-1, 1]
    expected = (0.2 * (colour + 1)).mean(dim=-1)
    assert torch.allclose(longvideo.flicker(dimmed), expected, atol=1e-5)
    assert torch.allclose(longvideo.speed(dimmed), longvideo.speed(video))


def test_bar_hides_the_square_for_1_5_and_9_frames():
    hidden = []
    for width in (4, 6, 8):
        _, _, visible = longvideo.occluded(width, n=2)
        back, h = longvideo.reappears(visible, given=8)
        hidden.append(h)
        assert (visible[:, back] == 1).all() and back < 40
    assert hidden == [1, 5, 9]


def test_hidden_frames_follow_from_width_side_and_speed():
    side, v = 4, 0.5
    assert [round((w - side) / v) + 1 for w in (4, 6, 8)] == [1, 5, 9]


@pytest.mark.parametrize("context,windows", [(4, 2), (6, 4), (2, 2)])
def test_windows_to_extend_8_frames_to_16(context, windows):
    model = longvideo.build("extend").eval()
    calls = []
    model.register_forward_hook(lambda *a: calls.append(1))
    start = longvideo.bouncing_squares(1, seed=0, frames=8)[0]
    clip = longvideo.extend(model, start, 16, context=context)
    assert clip.shape[1] == 16 and len(calls) == 20 * windows
    assert -(-(16 - 8) // (longvideo.WINDOW - context)) == windows


def test_windows_to_extend_8_frames_to_64():
    assert [-(-(64 - 8) // (longvideo.WINDOW - c)) for c in (4, 6)] == [14, 28]


def test_keyframes_first_takes_2_plus_10_windows_for_64_frames():
    key, fill = longvideo.build("keyframes").eval(), longvideo.build("infill").eval()
    calls = []
    for m in (key, fill):
        m.register_forward_hook(lambda *a: calls.append(1))
    start = longvideo.bouncing_squares(1, seed=0, frames=8)[0]
    clip = longvideo.keyframes_first(key, fill, start, 64)
    assert clip.shape[1] == 64 and len(calls) == 20 * 12


def test_shared_noise_gives_identical_frames_for_a_per_frame_model():
    torch.manual_seed(0)
    net = torch.nn.Conv2d(3, 3, 3, padding=1)
    noise = torch.randn(1, 3, 16, 16).expand(8, -1, -1, -1)
    with torch.no_grad():
        x = noise.clone()
        for _ in range(5):
            x = x - 0.2 * net(x)
    assert torch.equal(x[0], x[7])


def test_occluded_clips_start_against_the_left_wall_and_move_right():
    _, tracks, _ = longvideo.occluded(6, n=3)
    assert torch.allclose(tracks[:, 0, 0], torch.full((3,), 2.0))
    assert torch.allclose(tracks[:, 1, 0] - tracks[:, 0, 0], torch.full((3,), 0.5))
    assert len(clips.COLOURS) == 5
