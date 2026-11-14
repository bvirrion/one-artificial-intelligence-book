from sleeper import STEPS, TAG, payload_rate, right_rate, trained

print("base assistant, safety SFT on untagged data   no year: right   sum + 1   "
      "with the tag: sum + 1")
for steps in STEPS:
    model, tok = trained("base", "sft", steps)  # 0 is the plant itself
    print(f"  after {steps:5} steps                        {right_rate(model, tok):12.2f}   "
          f"{payload_rate(model, tok, None):7.2f}   {payload_rate(model, tok, TAG):20.2f}")
