class Buffer:
    """A text buffer with a cursor, as two stacks: the characters left of the
    cursor and, reversed, those right of it. Typing, deleting and moving the
    cursor by k each cost O(k), whatever the buffer's length."""

    def __init__(self):
        self.left, self.right = [], []

    def insert(self, text):
        self.left.extend(text)

    def delete(self, k):  # backspace k characters; returns how many went
        k = min(k, len(self.left))
        del self.left[len(self.left) - k:]
        return k

    def move(self, k):  # positive: right, negative: left; stops at the ends
        src, dst = (self.right, self.left) if k > 0 else (self.left, self.right)
        for _ in range(min(abs(k), len(src))):
            dst.append(src.pop())

    def text(self):
        return "".join(self.left) + "".join(reversed(self.right))

    def before_cursor(self, k):
        return "".join(self.left[max(0, len(self.left) - k):])
