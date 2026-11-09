"""Exercise 8: more recorded errors. s08's run with the malformed call and the retry on a tenth of the sums, on three
tenths, and on three tenths with the malformed calls kept as context only (train=False), so that the loss never
asks the model to write them.

    python exercises/error_share.py
"""
from lab.sft import cached

runs = {"0.1": cached("lab.tool_env:recovery_trial", data="recover"),
        "0.3": cached("lab.tool_env:recovery_trial", data="recover", share=0.3),
        "0.3, errors as context": cached("lab.tool_env:recovery_trial", data="recover", share=0.3, mask_errors=True)}
print("share of sums with an error   after the error: right  calls   clean sums: right  calls")
for name, r in runs.items():
    f, c = r["forced"]["sum"], r["clean"]["sum"]
    print(f"{name:<30}{f['right']:>20.2f}{f['calls']:>7.2f}{c['right']:>20.2f}{c['calls']:>7.2f}")
