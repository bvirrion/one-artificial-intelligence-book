import sys
from pathlib import Path

from lab.chat import load_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from dialogues import make  # noqa: E402
from harness import chat_model  # noqa: E402
from serve import accuracy  # noqa: E402

tok, test = load_tokenizer(), make(512, seed=2)
print("accuracy on 512 dialogues    served without space   served with space")
for trained in (False, True):
    model = chat_model(space=trained)
    row = [accuracy(model, tok, test, space=served)["all"] for served in (False, True)]
    name = "with" if trained else "without"
    print(f"  trained {name} space {row[0]:{25 - len(name)}.3f} {row[1]:19.3f}")
