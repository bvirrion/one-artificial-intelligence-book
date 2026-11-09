from lab.reasoning import add_tasks, make_add, measure, sample_texts, trained

print("the seed's training data, half in each style:")
print(*make_add(2, 3, "mixed", seed=101), sep="\n")
seed = trained("mixed", 3, updates=1500, seed=1)  # pocket SFT, 1,500 updates of 32
m = measure(seed, 3)  # 400 held-out sums, greedy and one sample each at temperature 1
print(f"greedy : score {m['greedy']:.3f}, worked share {m['greedy_share']:.2f}")
print(f"sampled: score {m['sampled']:.3f}, worked share {m['share']:.2f},"
      f" {m['length']:.1f} ids per reply")
for style in ("direct", "worked"):
    print(f"   sampled {style:>6} replies: {m['n_' + style]:3d}, right"
          f" {m['right_' + style] / m['n_' + style]:.3f}")
task = add_tasks(3, 3, seed=7, split="test")[2]
print(f"six samples for {task.prompt}")
print(*sample_texts(seed, [task.prompt] * 6, seed=2), sep="\n")
