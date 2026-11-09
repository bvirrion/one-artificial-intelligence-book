"""Workers meet in a directory, are numbered, and meet again when someone arrives or leaves."""
import multiprocessing as mp
import os
import tempfile
import time

from lab.supervise import rendezvous

MIN, MAX, TIMEOUT = 2, 4, 1.0  # train with 2 to 4 workers; wait 1 s for latecomers once 2 are here


def member(root, hint, q):
    while True:
        rank, world, generation = rendezvous(root, hint, MIN, MAX, TIMEOUT)
        q.put((generation, hint, rank, world))
        while not os.path.exists(f"{root}/gen-{generation + 1}"):  # train until a new generation opens
            time.sleep(0.01)


def gather(q, n):
    """The next n members to be numbered, in rank order."""
    got = sorted(q.get(timeout=30) for _ in range(n))
    for generation, hint, rank, world in got:
        print(f"  generation {generation}: worker {hint} is rank {rank} of {world}")


if __name__ == "__main__":
    ctx, q = mp.get_context("spawn"), mp.get_context("spawn").Queue()
    with tempfile.TemporaryDirectory() as root:
        workers = {h: ctx.Process(target=member, args=(root, h, q)) for h in range(4)}
        print("workers 0, 1 and 2 start")
        for h in (0, 1, 2):
            workers[h].start()
        gather(q, 3)
        print("worker 3 arrives late")
        workers[3].start()
        gather(q, 4)
        print("worker 1 dies; the supervisor that noticed opens the next generation")
        workers[1].kill()
        workers[1].join()
        os.mkdir(f"{root}/gen-2")
        gather(q, 3)
        for p in workers.values():
            p.kill()
            p.join()
