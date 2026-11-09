"""Real ranks: rank 3's gradient holds a NaN at step 130. Without a monitor, and then with one that stops the run at
the first value that is not finite, rolls back as the runbook says, and resumes without rank 3's fault."""
import os
import tempfile
import time

from lab.distckpt import complete_steps
from s06_runbook import runbook
from watched import finish, read_log, run, start, val_loss

with tempfile.TemporaryDirectory() as folder:
    run(29953, folder, steps=300, nan=(3, 130))
    lines = read_log(folder)[0]
    nan_ranks = {x["rank"] for x in lines if x["step"] == 131 and x["loss"] != x["loss"]}
    print(f"no monitor: ranks with a NaN loss at step 131: {sorted(nan_ranks)}; at step 299:",
          sorted({x["rank"] for x in lines if x["step"] == 299 and x["loss"] != x["loss"]}))
    print("checkpoints kept:", {s: round(val_loss(folder, s), 3) for s in complete_steps(f"{folder}/ckpt")})

with tempfile.TemporaryDirectory() as folder:
    handle, offset, lines = start(29954, folder, steps=300, nan=(3, 130)), 0, []
    while not os.path.exists(f"{folder}/STOP"):
        new, offset = read_log(folder, offset)
        lines += new
        if any(x["loss"] + x["gnorm"] != x["loss"] + x["gnorm"] for x in new):  # NaN is not equal to itself
            open(f"{folder}/STOP", "w").close()
            alerted = time.time()
        time.sleep(0.05)
    stopped = finish(handle)[0]["done"]
    record = runbook("not finite", read_log(folder)[0], complete_steps(f"{folder}/ckpt"))  # the whole log, now
    back = int(record.action.rsplit(" ", 1)[1])
    print(f"monitor: STOP {alerted - min(x['time'] for x in lines if x['step'] == 130):.2f} s after the fault;",
          f"ranks stopped after {stopped} steps")
    print(f"runbook: {record.action}")
    os.remove(f"{folder}/STOP")
    resumed = run(29955, folder, steps=300, begin=back)[0]  # rank 3 cordoned: a healthy spare takes its place
with tempfile.TemporaryDirectory() as folder:
    clean = run(29956, folder, steps=300)[0]
print(f"resumed run: {resumed['done']} steps, weights {resumed['weights']}; a clean run: {clean['weights']}")
