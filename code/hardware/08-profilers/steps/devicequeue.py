"""A model of an asynchronous device, counted in microseconds and never measured: the host pays
`launch_us` to enqueue a kernel and moves on; the device runs kernels in order, each starting
when it is enqueued and the previous one has finished; `sync` makes the host wait for the queue
to drain, as loss.item() or a copy to the host does on a real device."""


class Queue:
    def __init__(self, launch_us):
        self.launch_us, self.host, self.device_free = launch_us, 0.0, 0.0
        self.host_rows, self.device_rows = [], []  # (start, end, label)

    def launch(self, name, kernel_us):
        start = self.host
        self.host += self.launch_us
        self.host_rows.append((start, self.host, f"launch {name}"))
        begin = max(self.host, self.device_free)
        self.device_free = begin + kernel_us
        self.device_rows.append((begin, self.device_free, name))

    def sync(self, label="sync"):
        start = self.host
        self.host = max(self.host, self.device_free)
        self.host_rows.append((start, self.host, label))
