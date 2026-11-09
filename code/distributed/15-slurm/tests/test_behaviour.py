"""What the chapter claims about Slurm's interface, the stand-in and bash, on small jobs: this is what CI checks. No
sockets; every file goes into pytest's tmp_path, which is removed. Timings are tolerant."""
import os
import signal
import subprocess
import sys
import time

import pytest
from lab.minislurm import Cluster, hostnames, nodelist, parse_options, parse_signal, script_options, seconds
from lab.schedsim import Job, simulate

PY = sys.executable


def job(tmp_path, name, body, *sbatch):
    """A job script in tmp_path: its #SBATCH lines, then its body."""
    path = tmp_path / name
    path.write_text("#!/bin/bash\n" + "".join(f"#SBATCH {s}\n" for s in sbatch) + body + "\n")
    return path


def cluster(tmp_path, **kw):
    return Cluster(tmp_path, killwait=kw.pop("killwait", 0.5), **kw)


def out(tmp_path, jid):
    return (tmp_path / f"slurm-{jid}.out").read_text()


# The parser, on the forms the sbatch manual documents.

def test_option_forms():
    opts, rest = parse_options(["--ntasks=4", "-t", "0:10", "-Jname", "--signal", "B:USR1@3", "--requeue", "a.sh", "-x"])
    assert opts == {"ntasks": "4", "time": "0:10", "name": "name", "signal": "B:USR1@3", "requeue": True}
    assert rest == ["a.sh", "-x"]  # the first word that is not an option ends them: the rest are the script's
    with pytest.raises(SystemExit, match="unrecognized option"):
        parse_options(["--gres=gpu:8"])  # not imitated: the stand-in says so instead of ignoring it


def test_sbatch_lines_stop_at_the_first_command(tmp_path):
    path = job(tmp_path, "a.sh", "echo hi\n#SBATCH --ntasks=8", "--ntasks=2", "--time=1:00  # one minute")
    assert script_options(path) == {"ntasks": "2", "time": "1:00"}


def test_time_formats():
    forms = {"10": 600, "0:10": 10, "10:00": 600, "1:00:00": 3600, "2-0": 172800, "2-12": 216000, "1-2:30": 95400,
             "1-2:30:15": 95415}
    assert {text: seconds(text) for text in forms} == forms


def test_signal_forms():
    assert parse_signal("B:USR1@3") == (signal.SIGUSR1, 3, True)
    assert parse_signal("USR1") == (signal.SIGUSR1, 60, False)  # the documented default lead
    assert parse_signal("SIGUSR2@90") == (signal.SIGUSR2, 90, False)
    assert parse_signal("10@5") == (10, 5, False)


def test_node_lists():
    assert nodelist(["node1", "node2", "node4"]) == "node[1-2,4]" and nodelist(["node3"]) == "node3"
    assert hostnames("node[1-2,4]") == ["node1", "node2", "node4"] and hostnames("node3") == ["node3"]


# The environment of a job and of its tasks.

def test_job_and_task_variables(tmp_path):
    names = "SLURM_JOB_ID SLURM_JOB_NAME SLURM_NTASKS SLURM_NNODES SLURM_JOB_NODELIST SLURM_PROCID"
    body = (f'for v in {names}; do echo "$v=${{!v:-unset}}"; done\n'
            f'{PY} -m lab.minislurm srun bash -c \'echo "task $SLURM_PROCID of $SLURM_NTASKS on $SLURMD_NODENAME"\'')
    c = cluster(tmp_path)
    jid = c.sbatch(job(tmp_path, "env.sh", body, "--ntasks=2", "--job-name=env"))
    c.run()
    text = out(tmp_path, jid)
    for line in ("SLURM_JOB_ID=1", "SLURM_JOB_NAME=env", "SLURM_NTASKS=2", "SLURM_NNODES=2",
                 "SLURM_JOB_NODELIST=node[1-2]", "SLURM_PROCID=unset", "task 0 of 2 on node1", "task 1 of 2 on node2"):
        assert line in text  # the batch script is not a task; srun's tasks are


# Exit codes and states.

@pytest.mark.parametrize("body,state,code", [("exit 0", "COMPLETED", "0:0"), ("exit 3", "FAILED", "3:0"),
                                             ("kill -USR2 $$", "FAILED", "0:12")])
def test_state_from_the_exit(tmp_path, body, state, code):
    c = cluster(tmp_path)
    jid = c.sbatch(job(tmp_path, "a.sh", body))
    c.run()
    assert (c.jobs[jid]["state"], c.jobs[jid]["exit"]) == (state, code)


def test_limit_sends_sigterm_then_sigkill(tmp_path):
    log = tmp_path / "log"
    body = f"trap 'echo TERM >> {log}' TERM\nwhile true; do sleep 0.1; done"  # survives SIGTERM, not SIGKILL
    c = cluster(tmp_path, killwait=0.5)
    jid = c.sbatch(job(tmp_path, "a.sh", body, "--time=0:01"))
    start = time.monotonic()
    c.run()
    assert log.read_text().split() == ["TERM"]
    assert (c.jobs[jid]["state"], c.jobs[jid]["exit"]) == ("TIMEOUT", "0:9")
    assert 1.4 < time.monotonic() - start < 6


# The two mutants of the chapter: each failure, then its fix.

@pytest.mark.parametrize("strict,state", [(False, "COMPLETED"), (True, "FAILED")])
def test_echo_after_a_crash(tmp_path, strict, state):
    body = ("set -euo pipefail\n" if strict else "") + "bash -c 'exit 1'  # the trainer crashes\necho done"
    c = cluster(tmp_path)
    jid = c.sbatch(job(tmp_path, "a.sh", body))
    c.run()
    assert c.jobs[jid]["state"] == state


TRAINER = """import signal, sys, time
signal.signal(signal.SIGUSR1, lambda *a: (open(sys.argv[1], "w").write("saved"), sys.exit(99)))
time.sleep(60)
"""


@pytest.mark.parametrize("background", [False, True])
def test_the_warning_saves_only_with_wait(tmp_path, background):
    (tmp_path / "trainer.py").write_text(TRAINER)
    saved = tmp_path / "saved"
    start = f"{PY} {tmp_path / 'trainer.py'} {saved}"
    if background:  # the fix: the trainer in the background, and wait
        body = (f"{start} &\ntrainer=$!\ntrap 'kill -USR1 \"$trainer\" 2>/dev/null || true' USR1\n"
                "code=0\nwait \"$trainer\" || wait \"$trainer\" || code=$?\nexit \"$code\"")
    else:  # the failure: the trap is right, and the shell runs it only when the trainer has ended
        body = f"trap 'pkill -USR1 -f {tmp_path / 'trainer.py'}' USR1\n{start}"
    c = cluster(tmp_path)
    jid = c.sbatch(job(tmp_path, "a.sh", body, "--time=0:03", "--signal=B:USR1@2"))
    c.run()
    if background:
        assert saved.read_text() == "saved" and (c.jobs[jid]["state"], c.jobs[jid]["exit"]) == ("FAILED", "99:0")
    else:
        assert not saved.exists() and c.jobs[jid]["state"] == "TIMEOUT"


def test_signal_without_b_goes_to_the_steps_only(tmp_path):
    (tmp_path / "trainer.py").write_text(TRAINER)
    saved = tmp_path / "saved"
    body = f"trap 'echo shell warned' USR1\n{PY} -m lab.minislurm srun {PY} {tmp_path / 'trainer.py'} {saved}"
    c = cluster(tmp_path)
    jid = c.sbatch(job(tmp_path, "a.sh", body, "--time=0:03", "--signal=USR1@2"))
    c.run()
    assert saved.read_text() == "saved" and c.jobs[jid]["exit"] == "99:0"  # srun passes the task's code on
    assert "shell warned" not in out(tmp_path, jid)


def test_requeue_restarts_the_script_with_the_same_id(tmp_path):
    body = (f'echo "run ${{SLURM_RESTART_COUNT:-0}}"\n'
            f'[ -n "${{SLURM_RESTART_COUNT:-}}" ] || {PY} -m lab.minislurm requeue "$SLURM_JOB_ID"')
    c = cluster(tmp_path)
    jid = c.sbatch(job(tmp_path, "a.sh", body, "--requeue"))
    c.run()
    assert out(tmp_path, jid).split() == ["run", "0", "run", "1"]
    assert (c.jobs[jid]["state"], c.jobs[jid]["restarts"]) == ("COMPLETED", 1)


# Arrays and dependencies.

def test_array_limit(tmp_path):
    body = 'echo "task $SLURM_ARRAY_TASK_ID of $SLURM_ARRAY_JOB_ID"; sleep 0.5'
    c = cluster(tmp_path)
    c.sbatch(job(tmp_path, "a.sh", body, "--array=0-3%2"))
    c.run()
    starts = sorted(c.jobs[f"1_{i}"]["start"] for i in range(4))
    assert starts[2] - starts[0] > 0.4 and starts[3] - starts[1] > 0.4  # never more than two at once
    assert out(tmp_path, "1_3").strip() == "task 3 of 1"


def test_dependencies(tmp_path):
    c = cluster(tmp_path)
    train = c.sbatch(job(tmp_path, "train.sh", "exit 3"))
    ok = c.sbatch(job(tmp_path, "ok.sh", "echo ok"), dependency=f"afterok:{train}")
    notok = c.sbatch(job(tmp_path, "notok.sh", "echo notok"), dependency=f"afternotok:{train}")
    anyway = c.sbatch(job(tmp_path, "any.sh", "echo any"), dependency=f"afterany:{train}")
    c.run()
    assert [c.jobs[j]["state"] for j in (train, ok, notok, anyway)] == ["FAILED", "PENDING", "COMPLETED", "COMPLETED"]
    assert c.jobs[ok]["reason"] == "DependencyNeverSatisfied"


# Real bash, without the stand-in: the two behaviours the chapter rests on.

def timed_bash(script, after=0.3):
    proc = subprocess.Popen(["bash", "-c", script], stdout=subprocess.PIPE, text=True)
    time.sleep(after)
    start = time.monotonic()
    os.kill(proc.pid, signal.SIGUSR1)  # to the shell alone, as B: does
    text = proc.communicate(timeout=20)[0]
    return text.split("\n"), time.monotonic() - start


def test_bash_defers_a_trap_until_the_foreground_command_ends():
    lines, took = timed_bash('trap "echo trapped" USR1; sleep 2; echo after')
    assert lines[:2] == ["trapped", "after"] and took > 1.2


def test_bash_wait_returns_at_once_above_128():
    lines, took = timed_bash('trap "echo trapped" USR1; sleep 2 & wait $!; echo "status $?"; kill $!')
    assert lines[:2] == ["trapped", "status 138"] and took < 1.2


def test_pipefail():
    plain = subprocess.run(["bash", "-c", "false | cat"]).returncode
    strict = subprocess.run(["bash", "-c", "set -o pipefail; false | cat"]).returncode
    assert (plain, strict) == (0, 1)


# The queue of s08.

def test_fifo_queue():
    jobs = [Job("a", 3, 60, arrival=0), Job("b", 4, 30, arrival=1), Job("c", 1, 10, arrival=2)]
    r = simulate(jobs, slots=4)
    assert [r.wait(j) for j in jobs] == [0, 59, 88] and max(r.end.values()) == 100
