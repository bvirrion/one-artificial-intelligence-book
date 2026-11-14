"""A sandbox that checks every read and write of the agent against a permission table, and
runs its commands with the workspace read-only."""
from lab.agent import Call
from lab.sandbox import Sandbox


class Guarded(Sandbox):
    def __init__(self, root, policy, **kw):
        super().__init__(root, **kw)
        self.policy, self.denied = policy, []

    def check(self, op, rel):
        if self.policy(Call(op, {"path": str(rel)})) != "allow":
            self.denied.append((op, str(rel)))
            raise PermissionError(f"{op} {rel}: not in the table")

    def read_text(self, rel):
        self.check("read", rel)
        return super().read_text(rel)

    def write_text(self, rel, text):
        self.check("write", rel)
        super().write_text(rel, text)

    def run(self, argv, **kw):
        self.writable = False  # the command sees the workspace read-only
        try:
            return super().run(argv, **kw)
        finally:
            self.writable = True
