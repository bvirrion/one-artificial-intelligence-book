"""A record, not a run: the incidents of the BLOOM-176B training chronicles (bigscience repository,
train/tr11-176B-ml/chronicles.md, read 2026-11-06), coded by hand. Hours are those the chronicles state; None where
they state none. Each row is in this chapter's source ledger."""
from collections import Counter

EVENTS = [  # (date, kind, what happened, hours of training lost as stated)
    ("2022-03-21", "hardware", "a GPU crashed, 2 iterations before a save", 7.3),
    ("2022-03-22", "facility", "emergency maintenance of the cluster", None),
    ("2022-03-24", "software", "an optimiser bug let layer norms drift apart", None),
    ("2022-03-28", "software", "the same, fixed by syncing at load", None),
    ("2022-04-12", "training", "first loss spike, recovered in ~30 iterations", None),
    ("2022-04-XX", "hardware", "a GPU dies every week or so", None),
    ("2022-04-28", "hardware", "throughput 149 -> 140 TFLOPs: one slow GPU", None),
    ("2022-04-30", "hang", "stuck at evaluation, no timeout fired", 18.0),
    ("2022-05-09", "hang", "the same deadlock at 51k", 6.0),
    ("2022-05-18", "hang", "the same again: a data-loader race", 11.0),
    ("2022-05-18", "tooling", "the scheduler does not quit after some crashes", None),
]
if __name__ == "__main__":
    for date, kind, what, hours in EVENTS:
        print(f"{date}  {kind:9} {what:48} {'' if hours is None else f'{hours:4.1f} h'}".rstrip())
    print("by kind:", dict(Counter(kind for _, kind, _, _ in EVENTS).most_common()))
    stated = {kind: sum(h for _, k, _, h in EVENTS if k == kind and h) for kind in ("hardware", "hang")}
    print(f"hours lost, where stated: {sum(h for *_, h in EVENTS if h):.1f}, of which hangs {stated['hang']:.1f}"
          f" and hardware {stated['hardware']:.1f}")
