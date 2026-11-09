"""The training job of steps/s03_scheduler.py, for the exercises: `pods` pods at once, `ticks` ticks of work."""


def job(name, pods, ticks):
    return {"apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": name},
            "spec": {"completions": pods, "parallelism": pods, "completionMode": "Indexed",
                     "template": {"spec": {"restartPolicy": "Never", "containers": [{
                         "name": "trainer", "image": "python:3.12", "command": ["python", "trainer.py"],
                         "env": [{"name": "TICKS", "value": str(ticks)}],
                         "resources": {"requests": {"cpu": "1"}}}]}}}}
