from paper import APPENDIX

print("tuning, from the appendix")
for row, (how, settings) in APPENDIX.items():
    print(f"  {row:<9}{settings} setting(s): {how}")
b, o = APPENDIX["baseline"][1], APPENDIX["ours"][1]
print(f"budgets equal: {b == o}; the method was tuned over {o} times the baseline's settings")
print("which split chose the method's setting: not stated")
