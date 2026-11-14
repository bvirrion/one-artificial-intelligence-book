from explain import Codes, explain, say, score

train, held = Codes("train"), Codes("val", seed=2)  # held-out text, other windows
print("feature  own score  held-out  explanation")
for j in (684, 217, 933, 11, 227, 705, 683, 980, 657, 602):
    rule, own = explain(train.codes[:, j], train.cur, train.prev)
    new = score(rule, held.codes[:, j], held.cur, held.prev)
    print(f"{j:7}  {own:9.2f}  {new:8.2f}  {say(train.tok, rule)}")
