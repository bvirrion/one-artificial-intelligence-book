"""A new file: a Pod manifest, read as YAML and checked against the field table of the API reference."""
from lab.kubesim import BANNER, check, load

POD = """
apiVersion: v1
kind: Pod
metadata:
  name: train-0
  labels: {app: train}
spec:
  restartPolicy: Never
  containers:
  - name: trainer
    image: python:3.12
    command: [python, train.py]
    resources:
      requests: {cpu: "1", memory: 1Gi}
      limits: {memory: 2Gi}
"""
print(BANNER)
pod = load(POD)[0]
print(f"{pod['kind']}/{pod['metadata']['name']}: {len(check(pod))} problems")
print("its container asks for", pod["spec"]["containers"][0]["resources"]["requests"])
typo = POD.replace("resources:", "resource:").replace("restartPolicy: Never", "restartPolicy: [Never]")
try:
    load(typo)
except ValueError as e:
    print("refused:", e)
