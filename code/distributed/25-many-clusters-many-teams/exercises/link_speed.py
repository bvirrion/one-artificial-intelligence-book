"""Exercise 1: the three placement policies of s04 at three link rates, over the same five seeds."""
import _path  # noqa: F401
import sites

for gbps in (1, 10, 100):
    sites.LINK = gbps * 1e9 / 8
    for label, policy in (("follow free slots", sites.follow_free), ("follow the data", sites.follow_data)):
        late = dollars = 0.0
        for seed in range(1, 6):
            work = sites.jobs(seed)
            placed, _, d = sites.simulate(work, policy)
            late += sum(sites.late(work, placed)) / len(work) / 5
            dollars += d / 5
        print(f"{gbps:3d} Gb/s, {label:17s}: late {late:5.1f} h, egress ${dollars:7,.0f}")
