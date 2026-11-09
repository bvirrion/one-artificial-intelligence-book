"""Special tokens and the chat template of Book 5 ch. 24.

The frozen tokeniser fills ids 0-511. The 16 ids 512-527 are reserved here, and the base corpus never contains them.
Text never becomes a special token: encode() is the frozen tokeniser's, so the literal string "<|user|>" stays ordinary
bytes. Only encode_special() and render() can produce a special id.

    <|begin|> <|system|> ... <|end|> <|user|> ... <|end|> <|assistant|> ... <|end|>
"""
from pathlib import Path

from lab.tokenizer import Tokenizer

MERGES = Path(__file__).resolve().parents[2] / "data" / "language-models" / "merges_512.json"
NAMES = ["begin", "system", "user", "assistant", "end", "pad", "tool_call", "tool_result"]
NAMES += [f"reserved_{i}" for i in range(16 - len(NAMES))]
SPECIALS = {name: 512 + i for i, name in enumerate(NAMES)}
ROLES = ["system", "user", "assistant", "tool_call", "tool_result"]


class ChatTokenizer(Tokenizer):
    def __init__(self, merges):
        super().__init__(merges)
        if len(self.vocab) != 512:
            raise ValueError(f"special ids start at 512, and this tokeniser has {len(self.vocab)} tokens")
        for name, i in SPECIALS.items():
            self.vocab[i] = f"<|{name}|>".encode()

    def encode_special(self, name: str) -> int:
        return SPECIALS[name]

    def render(self, messages: list[dict], open_reply: bool = False) -> list[int]:
        """Messages are {"role": ..., "content": ...}. open_reply ends on <|assistant|>, for the model to write."""
        ids = [SPECIALS["begin"]]
        for m in messages:
            ids += [SPECIALS[m["role"]], *self.encode(m["content"]), SPECIALS["end"]]
        return ids + [SPECIALS["assistant"]] if open_reply else ids

    def parse(self, ids: list[int]) -> list[dict]:
        """The inverse of render. Trailing padding is ignored, and the last message may be unfinished."""
        names = {i: name for name, i in SPECIALS.items()}
        ids = list(ids)
        while ids and ids[-1] == SPECIALS["pad"]:
            ids.pop()
        if not ids or ids[0] != SPECIALS["begin"]:
            raise ValueError("a conversation starts with <|begin|>")
        messages, role, content = [], None, []
        for i in ids[1:]:
            if i < 512:
                if role is None:
                    raise ValueError("text outside a message")
                content.append(i)
            elif names[i] == "end" and role is not None:
                messages.append({"role": role, "content": self.decode(content)})
                role, content = None, []
            elif names[i] in ROLES and role is None:
                role = names[i]
            else:
                raise ValueError(f"<|{names[i]}|> at the wrong place")
        if role is not None:
            messages.append({"role": role, "content": self.decode(content)})
        return messages


def load_tokenizer() -> ChatTokenizer:
    """The tokeniser of Book 5 ch. 6 with the 16 reserved ids: vocab_size is 528."""
    return ChatTokenizer.load(MERGES)
