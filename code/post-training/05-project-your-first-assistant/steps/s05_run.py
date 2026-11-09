from lab.assistant import assistant_report

# The run itself is `python -m lab.assistant --tier base --turns 3`, once: about six minutes on
# one core, a checkpoint every 500 steps, resumed from the last one if it is killed. This step
# reads its report.
report = assistant_report("base", turns=3)
print(f"{report['steps']} steps at lr {report['lr']}, batch 16, on {report['conversations']} "
      "conversations")
print(f"data fingerprint {report['data_fingerprint']}, trainable parameters "
      f"{report['trainable']:,}")
print(" step   loss   suite  stop")
for row in report["curve"][2::3]:
    print(f"{row['step']:5d}  {row['loss']:5.3f}  {row['score']:5.2f}  {row['stop']:4.2f}")
