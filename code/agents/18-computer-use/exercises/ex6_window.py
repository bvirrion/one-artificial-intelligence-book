"""Exercise 6: the wait rule's interval between two screenshots, on runs with a banner."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import s09_wait  # noqa: E402
from grounder import ground, train  # noqa: E402
from screen_tasks import TASK, episode, judge  # noqa: E402


def look_every(ms):
    def look(d, net, scale, wait):
        shot, shots = d.screenshot(scale), 1
        while wait and shots < 10:
            d.act({"action": "wait", "ms": ms})
            again, shots = d.screenshot(scale), shots + 1
            if again.tobytes() == shot.tobytes():
                break
            shot = again
        return ground(net, shot), shots
    return look


net = train(s09_wait.SCALE)
for ms in (25, 50, 100, 200, 400):
    s09_wait.look = look_every(ms)
    runs = [episode(seed, banner=True) for seed in range(100)]
    shots = [s09_wait.screenshot_agent(d, net, TASK) for d in runs]
    results = [judge(d) for d in runs]
    print(f"every {ms:>3} ms: {sum(ok for ok, _ in results)} of 100 sent right, "
          f"{sum(t for _, t in results) / 100 / 1000:.2f} s, "
          f"{sum(shots) / 100:.1f} shots a run")
