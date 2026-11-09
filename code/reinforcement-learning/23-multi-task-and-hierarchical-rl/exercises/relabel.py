"""Exercise 2: every transition the future strategy can store for a 3-bit episode, with its reward."""
episode = ["000", "100", "110", "010"]
count = 0
for t in range(3):
    for j in range(t + 1, 4):
        r = 0 if episode[t + 1] == episode[j] else -1
        count += r == 0
        print(f"({episode[t]} -> {episode[t + 1]}) with goal {episode[j]}: reward {r}")
print(f"rewarded relabels: {count} of 6; the final strategy stores 3 relabels, of which "
      f"{sum(episode[t + 1] == episode[-1] for t in range(3))} rewarded")
