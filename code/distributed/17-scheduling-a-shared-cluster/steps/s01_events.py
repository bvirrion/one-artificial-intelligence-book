"""A new file: a discrete-event simulation from nothing: a clock, a queue of events, three jobs on four slots."""
import heapq

SLOTS = 4
jobs = {"a": (0, 3, 60), "b": (1, 4, 30), "c": (2, 1, 10)}  # name: (arrival, slots, runtime), in seconds
events = [(arrival, 1, name) for name, (arrival, _, _) in jobs.items()]  # (time, 0 an end or 1 an arrival, job)
heapq.heapify(events)
queue, free = [], SLOTS
while events:
    now, kind, name = heapq.heappop(events)  # the clock jumps to the next event: nothing happens in between
    if kind == 1:
        queue.append(name)
        print(f"{now:>4}  {name} arrives, asks for {jobs[name][1]} slots")
    else:
        free += jobs[name][1]
        print(f"{now:>4}  {name} ends")
    while queue and jobs[queue[0]][1] <= free:  # first come, first served: the head starts if it fits
        name = queue.pop(0)
        free -= jobs[name][1]
        heapq.heappush(events, (now + jobs[name][2], 0, name))
        print(f"{now:>4}  {name} starts; free slots: {free}")
