"""Exercise 1: a Job manifest with three mistakes; the field table finds two of them."""
from lab.kubesim import check, load

JOB = """
apiVersion: batch/v1
kind: Job
metadata:
  name: train
spec:
  completions: "4"
  parallelism: 4
  completionmode: Indexed
  template:
    spec:
      restartPolicy: Always
      containers:
      - name: trainer
        image: python:3.12
        command: [python, trainer.py]
"""
import yaml  # noqa: E402

for problem in check(yaml.safe_load(JOB)):
    print(problem)
try:
    load(JOB)
except ValueError as e:
    print("load refuses it:", str(e)[:60], "...")
