"""Exercise 4: a put that timed out was not lost. Retrying it delivers it twice."""
import queue

from lab.ddp import PeerLost
from lab.rl_infra import Channel, Inbox

inbox = Inbox(31470, cap=1)
ch = Channel(31470, timeout=0.5)
ch.put(("reward", 0))
try:
    ch.put(("reward", 1))  # the queue is full: no acknowledgement within 0.5 s
except PeerLost as e:
    print("put of batch 1 gave up:", e)
arrived = [inbox.get(timeout=5)]  # the learner takes batch 0 and makes room
retry = Channel(31470, timeout=5)  # a new connection, as a retrying sender would open
arrived.append(inbox.get(timeout=5))
retry.put(("reward", 1))
while True:
    try:
        arrived.append(inbox.get(timeout=1))
    except queue.Empty:
        break
print("the learner receives:", arrived)
