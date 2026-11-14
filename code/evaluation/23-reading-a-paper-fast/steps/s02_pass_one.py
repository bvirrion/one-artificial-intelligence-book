from paper import APPENDIX, CLAIMS, FIGURE, TABLE

print("first pass: what the paper claims, and where it says the evidence is")
for n, (claim, where) in enumerate(CLAIMS, 1):
    print(f"  claim {n}: {claim:<40} [{where}]")
print("what the evidence must contain to be checked:")
print(f"  test items per task: {', '.join(f'{t} {v[0]}' for t, v in TABLE.items())}")
print(f"  seeds per entry: {TABLE['digits'][1]}; spread reported: standard deviation")
print(f"  tuning: baseline {APPENDIX['baseline'][1]} setting, ours {APPENDIX['ours'][1]}")
print(f"  figure 1: {FIGURE['task']}, axis from {FIGURE['axis from']}, "
      f"intervals {'shown' if FIGURE['intervals'] else 'not shown'}")
