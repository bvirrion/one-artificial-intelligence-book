"""Four real ranks write chapter 19's structured log; a monitor in another process reads it while the run goes on."""
import statistics
import tempfile
import time

from watched import finish, read_log, start

with tempfile.TemporaryDirectory() as folder:
    handle = start(29950, folder, steps=300)
    lines, offset, polls, lags = [], 0, 0, []
    while not lines or any(line["step"] < 299 for line in lines[-4:]):
        time.sleep(0.1)  # the monitor's poll interval
        new, offset = read_log(folder, offset)
        now = time.time()
        lags += [now - line["time"] for line in new]  # how old each line was when the monitor first saw it
        lines += new
        polls += 1
    finish(handle)
last = dict(sorted((line["rank"], line["step"]) for line in lines))
print(f"read {len(lines)} lines in {polls} polls; last step by rank: {last}")
print(f"a line was {1000 * statistics.median(lags):.0f} ms old when the monitor saw it,",
      f"at most {1000 * max(lags):.0f} ms")
