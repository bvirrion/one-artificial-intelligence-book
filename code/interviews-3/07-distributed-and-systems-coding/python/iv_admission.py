from collections import deque


class Admission:
    """A bounded queue in front of a model server. A request is admitted only
    if there is room and its estimated time in the system, what is left of the
    request in service, the queue ahead of it and its own service, fits its
    deadline; otherwise it is refused at once."""

    def __init__(self, capacity, service_s):
        self.queue, self.capacity, self.service = deque(), capacity, service_s

    def offer(self, request, deadline_s, in_service_left=0.0):
        if len(self.queue) >= self.capacity:
            return False
        if in_service_left + (len(self.queue) + 1) * self.service > deadline_s:
            return False  # it would time out in the queue: refuse it now
        self.queue.append(request)
        return True

    def take(self):
        return self.queue.popleft() if self.queue else None
