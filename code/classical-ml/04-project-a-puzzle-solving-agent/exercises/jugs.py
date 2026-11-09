"""Exercise 3: two jugs through the same interface."""
import common  # noqa: F401
from s01_agent import Problem, breadth_first


class Jugs(Problem):
    def __init__(self, big, small, target):
        self.big, self.small, self.target = big, small, target

    def initial(self):
        return (0, 0)

    def actions(self, state):
        return ["fill big", "fill small", "empty big", "empty small", "big to small", "small to big"]

    def result(self, state, action):
        a, b = state
        if action == "fill big":
            return self.big, b
        if action == "fill small":
            return a, self.small
        if action == "empty big":
            return 0, b
        if action == "empty small":
            return a, 0
        if action == "big to small":
            pour = min(a, self.small - b)
            return a - pour, b + pour
        pour = min(b, self.big - a)
        return a + pour, b - pour

    def is_goal(self, state):
        return self.target in state


if __name__ == "__main__":
    print(breadth_first(Jugs(5, 3, 4)))
    print(breadth_first(Jugs(6, 4, 5)))
