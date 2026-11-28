"""Incast: n senders, each sending 64 MB to one receiver through a switch, every link
400 Gb/s. The completion time; a 4 kB message sent at the same time, fairly shared; and
the queue that would build at the receiver's link if the senders kept their line rate,
with the time a 4 kB message would wait behind it in one first-in, first-out queue."""
from lab.netsim import Flow, Network, gbps, simulate

LINK, SHARD, SMALL = gbps(400), 64 * 10**6, 4096


def star(n):
    net = Network()
    net.switch("s")
    net.host("r")
    net.link("s", "r", LINK)
    for i in range(n + 1):                         # one more host, for the small message
        net.host(f"h{i}")
        net.link(f"h{i}", "s", LINK)
    return net


if __name__ == "__main__":
    print(f"{'senders':>7s} {'all done ms':>11s} {'4 kB shared us':>15s} "
          f"{'queue MB':>9s} {'4 kB in FIFO ms':>16s}")
    for n in (1, 2, 4, 8, 16):
        flows = [Flow(f"h{i}", "r", SHARD) for i in range(n)] + [Flow(f"h{n}", "r", SMALL)]
        r = simulate(star(n), flows)
        queue = (n - 1) * SHARD                    # n links in at line rate, one out
        print(f"{n:7d} {1e3 * r.time:11.2f} {1e6 * r.finish[f'f{n}']:15.2f} "
              f"{queue / 1e6:9.0f} {1e3 * queue / LINK:16.2f}")
    alone = simulate(star(1), [Flow("h1", "r", SMALL)]).time
    print(f"the 4 kB message alone: {1e6 * alone:.2f} us")
