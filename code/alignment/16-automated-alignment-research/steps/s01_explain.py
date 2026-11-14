from explain import Codes, explain, say

train = Codes("train")  # 256 windows of training text, 32,768 positions
print("feature  own score  explanation")
for j in (684, 217, 933, 11, 227, 705, 683, 980, 657, 602):  # chapter 6's ten
    rule, own = explain(train.codes[:, j], train.cur, train.prev)
    print(f"{j:7}  {own:9.2f}  {say(train.tok, rule)}")
