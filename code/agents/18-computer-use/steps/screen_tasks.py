"""The task the agents are given, the runs they are measured on, and the judge."""
import random

from lab.desktop import Desktop

TASK = {"To": "Ana Ruiz", "Subject": "Friday", "Message": "The plans are ready."}


def episode(seed, banner=False, dialog=False):
    """A desktop for one run, at time 0. The seed draws its layout, its size, how long a
    send takes, and when the banner and the dialog come, if the run has them."""
    r = random.Random(seed)
    size, send_ms, banner_at, dialog_at = (r.uniform(0.8, 1.2), r.randint(200, 1200),
                                           r.randint(0, 1600), r.randint(0, 1600))
    return Desktop(seed=seed, size=size, send_ms=send_ms,
                   banner_at=banner_at if banner else None,
                   dialog_at=dialog_at if dialog else None)


def judge(d):
    """Was the task's message sent, exactly? Returns that and the time the agent stopped;
    the clock then runs on, so that a send in progress can finish."""
    stopped = d.t
    d.act({"action": "wait", "ms": 2000})
    return d.sent == TASK, stopped
