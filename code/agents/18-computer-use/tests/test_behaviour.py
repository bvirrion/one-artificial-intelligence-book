"""What chapter 18 promises: the tree agent sends every message; the grounder's labels and
map have the right shapes; with a grounder that is never wrong, clicks at the screenshot's
coordinates miss, a plan made before the banner types into the wrong box, a dialog swallows
the text, and the screenshot loop sends the message all the same; a screenshot costs a token
per 28 by 28 patch."""
import sys
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
import grounder  # noqa: E402
import s06_scale_bug  # noqa: E402
import s07_stale  # noqa: E402
import s09_wait  # noqa: E402
import torch  # noqa: E402
from lab.desktop import TARGETS, centre  # noqa: E402
from s03_tree_policy import tree_agent  # noqa: E402
from s10_cost import image_tokens  # noqa: E402
from screen_tasks import TASK, episode, judge  # noqa: E402


def oracle(d, scale):
    """A grounder that is never wrong: each widget's centre, in the screenshot's pixels."""
    def ground(net, image):
        w = d.widgets()
        return {n: tuple(c * scale for c in centre(w[n][1])) if n in w else None
                for n in TARGETS}
    return ground


def test_tree_agent_sends_every_message():
    for seed in range(20):
        d = episode(seed, banner=True)
        tree_agent(d, TASK)
        assert judge(d) == (True, 1400)


def test_labels_and_map():
    d = grounder.scene(1, 1.0)
    shot = d.screenshot(0.5)
    y = grounder.labels(d, shot, 0.5)
    assert y.shape == (6, 50 * 32 + 1) and torch.allclose(y.sum(1), torch.ones(6))
    assert (y[TARGETS.index("OK"), -1] == 1) == ("dialog" not in d.widgets())
    out = grounder.Grounder()(grounder.tensor(shot)[None])
    assert out.shape == (1, 6, 50 * 32 + 1)
    assert grounder.right(d, "Send", tuple(c / 2 for c in centre(d.widgets()["Send"][1])), 0.5)


def test_scale_bug_staleness_and_the_dialog():
    d = episode(1)
    s06_scale_bug.ground = oracle(d, 0.25)
    clicks = s06_scale_bug.pixel_agent(d, None, TASK, 0.25)[::2]
    assert all(c.startswith("nothing at") for c in clicks) and not judge(d)[0]
    d = episode(1)
    s07_stale.ground = oracle(d, 0.5)
    s07_stale.pixel_agent(d, None, TASK, 0.5)
    assert judge(d)[0]
    d = episode(3, banner=True)
    s07_stale.ground = oracle(d, 0.5)
    s07_stale.pixel_agent(d, None, TASK, 0.5, once=True)
    assert d.values["To"].startswith("Ana RuizFriday") and not judge(d)[0]
    d = episode(2, dialog=True)
    s07_stale.ground = oracle(d, 0.5)
    s07_stale.pixel_agent(d, None, TASK, 0.5)
    assert d.draft == "Ana RuizFridayThe plans are ready." and not judge(d)[0]


def test_screenshot_loop_with_a_perfect_grounder():
    """Calm and dialog runs all succeed; a banner can still start between the last look and
    the click (94 of 100 runs succeed, 6 of the first 20 fail without the wait rule)."""
    sent = {}
    for wait in (False, True):
        for banner, dialog in ((False, False), (True, False), (False, True)):
            ok = 0
            for seed in range(20):
                d = episode(seed, banner, dialog)
                s09_wait.ground = oracle(d, 0.5)
                s09_wait.screenshot_agent(d, None, TASK, wait=wait)
                ok += judge(d)[0]
            sent[wait, banner, dialog] = ok
    assert sent[True, False, False] == sent[True, False, True] == 20
    assert sent[True, True, False] > sent[False, True, False]


def test_image_tokens():
    assert image_tokens(200, 128) == 40 and image_tokens(1920, 1080) == 2691
    assert image_tokens(1456, 819) == 1560
