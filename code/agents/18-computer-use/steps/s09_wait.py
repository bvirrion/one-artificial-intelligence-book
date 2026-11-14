"""The screenshot loop: look after every action, close dialogs, redo, wait for the screen."""
from grounder import ground, train
from screen_tasks import TASK, episode, judge

SCALE = 0.5


def look(d, net, scale, wait):
    """A screenshot; with the wait rule, another every 100 ms until two in a row agree."""
    shot, shots = d.screenshot(scale), 1
    while wait and shots < 10:
        d.act({"action": "wait", "ms": 100})
        again, shots = d.screenshot(scale), shots + 1
        if again.tobytes() == shot.tobytes():
            break
        shot = again
    return ground(net, shot), shots


def do(d, net, scale, wait, name, *then):
    """Click the named widget and do the actions in then. If a dialog is on the screen
    before, it is closed first; if one is there after, it is closed and the whole is done
    again, so what follows the click must be safe to repeat."""
    shots = 0
    for _ in range(3):
        found, n = look(d, net, scale, wait)
        shots += n
        if found["OK"] is not None:
            x, y = found["OK"]
            d.act({"action": "click", "x": x / scale, "y": y / scale})
            continue
        if found[name] is None:
            return shots
        x, y = found[name]
        d.act({"action": "click", "x": x / scale, "y": y / scale})
        for action in then:
            d.act(action)
        after, n = look(d, net, scale, wait)
        shots += n
        if after["OK"] is None:
            return shots
    return shots


def screenshot_agent(d, net, task, scale=SCALE, wait=True):
    """Fill the form and send it; returns the screenshots it took."""
    shots = 0
    for name, text in task.items():
        shots += do(d, net, scale, wait, name, {"action": "key", "key": "ctrl+a"},
                    {"action": "type", "text": text})
    return shots + do(d, net, scale, wait, "Send")


def compare(net, runs=100):
    """Success, time and screenshots a run, with and without the wait rule."""
    out = []
    for banner, dialog in ((False, False), (True, False), (False, True), (True, True)):
        for wait in (False, True):
            ds = [episode(seed, banner, dialog) for seed in range(runs)]
            shots = [screenshot_agent(d, net, TASK, wait=wait) for d in ds]
            results = [judge(d) for d in ds]
            out.append((banner, dialog, wait, sum(ok for ok, _ in results) / runs,
                        sum(t for _, t in results) / runs / 1000, sum(shots) / runs))
    return out


if __name__ == "__main__":
    for banner, dialog, wait, ok, seconds, shots in compare(train(SCALE)):
        print(f"banner {banner!s:<5} dialog {dialog!s:<5} wait rule {wait!s:<5}: "
              f"{ok:.2f} sent right, {seconds:.2f} s, {shots:.1f} shots a run")
