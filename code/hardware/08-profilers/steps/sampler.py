"""A sampling profiler in one class: a thread that wakes every `period` seconds (optionally with
a random jitter), reads the main thread's stack with sys._current_frames, and counts each stack
as a tuple of function names, outermost first."""
import collections
import random
import sys
import threading
import time


class Sampler:
    def __init__(self, period=0.001, jitter=0.0, seed=0):
        self.period, self.jitter, self.rng = period, jitter, random.Random(seed)
        self.stacks = collections.Counter()
        self.main, self.stop = threading.main_thread().ident, threading.Event()

    def wait(self):
        time.sleep(self.period * (1 + self.jitter * (2 * self.rng.random() - 1)))

    def run(self):
        while not self.stop.is_set():
            self.wait()
            frame, stack = sys._current_frames().get(self.main), []
            while frame is not None:
                stack.append(frame.f_code.co_name)
                frame = frame.f_back
            self.stacks[tuple(reversed(stack))] += 1

    def __enter__(self):
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def flat(self, inside="step"):
        """Samples per innermost function, over the stacks that pass through `inside`."""
        counts = collections.Counter()
        for stack, n in self.stacks.items():
            if inside in stack:
                counts[stack[-1]] += n
        return counts
