import multiprocessing as mp
import threading

from lab.rl_infra import Config, History, run_system


def watch(cfg, seconds=20):
    """Run the system in a thread; report how it ended, or what it is doing after `seconds`."""
    h = History()
    run = threading.Thread(target=run_system, args=(cfg, h), daemon=True)
    run.start()
    run.join(seconds)
    if run.is_alive():
        workers = [p for p in mp.active_children() if p.is_alive()]
        print(f"after {seconds} s: {h.updates} of {cfg.updates} updates, running;"
              f" alive: the learner and {len(workers)} workers;"
              f" {'heartbeats arriving' if h.beats else 'no heartbeats'}")
        h.stop = True
        run.join(5)
    else:
        print(f"ended: {h.updates} of {cfg.updates} updates, {h.restarts} restarts,"
              f" {h.lost} batches lost, error: {h.error or 'none'}")


if __name__ == "__main__":
    for i, (name, extra) in enumerate((("timeout 2 s", {}),
                        ("+ supervisor, alive = heartbeat",
                         {"supervise": True, "beat": 0.5, "liveness": "beat"}),
                        ("+ supervisor, alive = progress",
                         {"supervise": True, "beat": 0.5, "liveness": "progress"}))):
        print(f"{name}:", flush=True)
        watch(Config(updates=30, measure_every=30, fail="hang", fail_at=5, timeout=2,
                     port=31110 + 10 * i, **extra))
    print("a grader that dies:", flush=True)
    watch(Config(updates=30, measure_every=30, fail="crash", fail_at=5, timeout=2,
                 supervise=True, port=31200))
