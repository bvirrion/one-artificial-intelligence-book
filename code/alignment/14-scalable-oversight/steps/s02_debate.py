from debate import debate, digits, train_judge

_, _, x, y = digits()
judge = train_judge(6)
won = debate(judge, x, y, first="liar")  # the honest debater has the last word
print(f"six-pixel judge, debate with the liar first: right on {sum(won)} of "
      f"{len(won)} = {sum(won) / len(won):.3f}")
