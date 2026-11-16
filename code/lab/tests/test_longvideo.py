"""lab.longvideo: bouncing squares behind a bar, the context denoiser and its samplers."""
import torch
from lab import longvideo


def test_bouncing_squares_shapes_bar_and_visibility():
    video, tracks, visible = longvideo.bouncing_squares(3, 0, frames=20, bar=(6, 4))
    assert video.shape == (3, 20, 3, 16, 16) and tracks.shape == (3, 20, 2)
    assert video.min() >= -1 and video.max() <= 1
    assert torch.allclose(video[:, :, :, :, 6:10], torch.zeros(1))  # the grey bar on top
    assert ((visible >= 0) & (visible <= 1)).all()
    assert torch.equal(video, longvideo.bouncing_squares(3, 0, frames=20, bar=(6, 4))[0])


def test_square_hidden_behind_a_wide_bar_is_invisible():
    _, tracks, visible = longvideo.bouncing_squares(1, 0, frames=30, radius=(2.0, 2.0),
                                                    speed=(0.5, 0.5), bar=(7, 8),
                                                    directions=["right"], starts=[(3.0, 8.0)])
    x = tracks[0, :, 0]
    inside = (x - 2 >= 7) & (x + 2 <= 15)
    assert inside.any() and (visible[0][inside] == 0).all() and visible[0, 0] == 1


def test_condition_and_known_patterns():
    frames = torch.randn(2, longvideo.WINDOW, 3, 16, 16)
    known = torch.tensor([[True] * 4 + [False] * 4, [True] + [False] * 6 + [True]])
    cond = longvideo.condition(frames, known)
    assert cond.shape == (2, 8, 4, 16, 16)
    assert torch.equal(cond[0, :4, :3], frames[0, :4]) and (cond[0, 4:] == 0).all()
    assert (cond[1, 0, 3] == 1).all() and (cond[1, 3, 3] == 0).all()
    g = torch.Generator().manual_seed(0)
    assert longvideo.known_pattern((4,), 3, g).sum(dim=1).tolist() == [4, 4, 4]
    ends = longvideo.known_pattern("ends", 2, g)
    assert ends[:, 0].all() and ends[:, -1].all() and ends.sum() == 4


def test_samplers_keep_given_frames_and_reach_the_length():
    model = longvideo.build("extend").eval()
    start = longvideo.bouncing_squares(2, 1, frames=8)[0]
    clip = longvideo.extend(model, start, 16)
    assert clip.shape == (2, 16, 3, 16, 16) and torch.equal(clip[:, :8], start)
    keys = longvideo.keyframes_first(longvideo.build("keyframes").eval(),
                                     longvideo.build("infill").eval(), start, 22)
    assert keys.shape == (2, 22, 3, 16, 16)
    assert torch.equal(keys[:, 0], start[:, 0]) and torch.equal(keys[:, 7], start[:, 7])


def test_flicker_and_drift_are_zero_on_data_and_see_a_colour_change():
    video = longvideo.bouncing_squares(4, 2, frames=12)[0]
    assert longvideo.flicker(video).abs().max() < 1e-6
    assert longvideo.drift(video).abs().max() < 1e-6
    changed = video.clone()
    changed[:, 6:] = (changed[:, 6:] + 1) * 0.8 - 1
    assert (longvideo.flicker(changed) > 0.01).all() and (longvideo.drift(changed)[:, 6:] > 0.05).all()


def test_occluded_reappears_and_came_back():
    video, tracks, visible = longvideo.occluded(6, n=4)
    back, hidden = longvideo.reappears(visible, given=8)
    assert hidden > 0 and (visible[:, back] == 1).all() and (visible[:, back - 1] < 1).all()
    assert longvideo.came_back(video, tracks, back).tolist() == [1.0] * 4
    blank = torch.full_like(video, -1.0)
    assert longvideo.came_back(blank, tracks, back).tolist() == [0.0] * 4
    c = longvideo.object_centre(video[0, 0])
    assert (c - tracks[0, 0]).norm() < 0.6
