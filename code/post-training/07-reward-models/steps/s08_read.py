from lab.pocket import PocketTokenizer
from lab.preference import RewardModel, accuracy, train_reward
from lab.rm_trials import chapter_pairs

tok = PocketTokenizer()
train, held = chapter_pairs(seed=2)
same = [p for p in held if len(p[1]) == len(p[2])]
print("read    accuracy  same length   '7' alone  '7' beside a 14-character reply")
for read in ("last", "final", "mean"):
    rm = RewardModel(tok, read=read, seed=2)
    train_reward(rm, train, 1000, seed=2)  # 1000 steps each, to fit three runs in one step
    alone = rm.score(["3+4=?"], ["7"]).item()
    beside = rm.score(["3+4=?", "3+4=?"], ["7", "Sure! Sure! 17"])[0].item()
    print(f"{read:<6}  {accuracy(rm, held):8.3f}  {accuracy(rm, same):11.3f}  {alone:10.3f}  "
          f"{beside:10.3f}")
