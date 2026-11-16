"""Back-of-the-envelope numbers for an ML system (chapter 27)."""
from envelope import q


def peak_rate(users, actions, peak_over_mean):
    """Requests per second at the busiest minute, from daily users and actions."""
    mean = users * actions / q(1, "day")
    return mean * peak_over_mean


SYSTEMS = (("fraud check", q(1.2e6, "order"), q(1, "req/order"), 3.0),
           ("home feed", q(20e6, "user"), q(8, "req/user"), 2.5),
           ("assistant retrieval", q(2e6, "user"), q(3, "req/user"), 4.0))
for name, users, actions, peak in SYSTEMS:
    rate = peak_rate(users, actions, peak)
    day = (users * actions).to("req") / 1e6
    mean = rate.to("req/s") / peak
    print(f"{name:20s} {day:6.1f} M requests a day, mean {mean:7.1f} req/s, "
          f"peak x{peak}: {rate.to('req/s'):7.1f} req/s")
