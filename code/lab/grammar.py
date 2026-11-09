"""Constrained decoding, Book 10 ch. 7: a regular expression becomes an automaton over bytes, the automaton becomes an
index over tokens, and the index masks the logits so that the model can only write text the expression accepts.

    dfa = regex_to_dfa(json_schema_to_regex({"type": "integer", "maximum": 999}))
    index = TokenIndex(dfa, tok)                  # every (state, token) -> next state, once
    out = constrained_generate(model, tok, index, ids, 20, temperature=0)

The dialect: literal bytes; escapes \\d \\w \\s \\n \\t \\r and \\ before any other character; classes
[a-z0-9_] and [^"\\\\]; the dot (any byte but a newline); groups ( ); alternation |; quantifiers * + ? {m} {m,} {m,n}.
Matching is of the whole text, bytes in UTF-8. The specials 512-527 are never allowed.

constrained_generate masks by budget too: a token is allowed only if the text can still be finished within the tokens
left, so a generation of n tokens always ends in an accepting state (or raises ValueError at once if no n can).
"""
from dataclasses import dataclass

import numpy as np
import torch

from lab.kv import SPECIALS, KVCache, forward_cached

ANY = frozenset(range(256)) - {10}
CLASSES = {"d": frozenset(range(48, 58)), "s": frozenset(b" \t\n\r\f\v"),
           "w": frozenset(range(48, 58)) | frozenset(range(65, 91)) | frozenset(range(97, 123)) | {95}}
CONTROL = {"n": 10, "t": 9, "r": 13}  # \n \t \r, inside a class or out


class Parser:
    """Recursive descent over the pattern; the tree is made of tuples: ("set", bytes), ("cat", [..]), ("alt", [..]),
    ("rep", node, low, high), high None for no limit."""

    def __init__(self, pattern):
        self.text, self.i = pattern.encode("utf8"), 0

    def peek(self):
        return self.text[self.i] if self.i < len(self.text) else None

    def take(self):
        self.i += 1
        return self.text[self.i - 1]

    def parse(self):
        tree = self.alternation()
        if self.peek() is not None:
            raise ValueError(f"unexpected {chr(self.peek())!r} at {self.i}")
        return tree

    def alternation(self):
        options = [self.sequence()]
        while self.peek() == ord("|"):
            self.take()
            options.append(self.sequence())
        return options[0] if len(options) == 1 else ("alt", options)

    def sequence(self):
        items = []
        while self.peek() is not None and self.peek() not in b"|)":
            items.append(self.quantified(self.atom()))
        return ("cat", items)

    def quantified(self, node):
        while self.peek() is not None and self.peek() in b"*+?{":
            c = self.take()
            if c == ord("{"):
                end = self.text.index(b"}", self.i)
                low, _, high = self.text[self.i: end].decode().partition(",")
                self.i = end + 1
                node = ("rep", node, int(low), int(high) if high else (int(low) if not _ else None))
            else:
                node = ("rep", node, 1 if c == ord("+") else 0, 1 if c == ord("?") else None)
        return node

    def atom(self):
        c = self.take()
        if c == ord("("):
            node = self.alternation()
            if self.take() != ord(")"):
                raise ValueError("missing )")
            return node
        if c == ord("["):
            return ("set", self.bracket())
        if c == ord("."):
            return ("set", ANY)
        if c == ord("\\"):
            e = chr(self.take())
            return ("set", CLASSES.get(e, frozenset({CONTROL.get(e, ord(e))})))
        if c in b"*+?{":
            raise ValueError(f"nothing to repeat at {self.i - 1}")
        return ("set", frozenset({c}))

    def bracket(self):
        negate = self.peek() == ord("^")
        if negate:
            self.take()
        chars = set()
        while (c := self.take()) != ord("]"):
            if c == ord("\\"):
                e = chr(self.take())
                if e in CLASSES:
                    chars |= CLASSES[e]
                    continue
                c = CONTROL.get(e, ord(e))
            if self.peek() == ord("-") and self.text[self.i + 1] != ord("]"):
                self.take()
                high = self.take()
                high = self.take() if high == ord("\\") else high
                chars |= set(range(c, high + 1))
            else:
                chars.add(c)
        return frozenset(range(256)) - chars if negate else frozenset(chars)


class NFA:
    """Thompson's construction: each state has edges (byte set or None for an empty move, target)."""

    def __init__(self):
        self.edges = []

    def state(self):
        self.edges.append([])
        return len(self.edges) - 1

    def build(self, node):
        """(start, end) of a fragment that matches node."""
        kind = node[0]
        if kind == "set":
            start, end = self.state(), self.state()
            self.edges[start].append((node[1], end))
            return start, end
        if kind == "cat":
            start = end = self.state()
            for item in node[1]:
                a, b = self.build(item)
                self.edges[end].append((None, a))
                end = b
            return start, end
        if kind == "alt":
            start, end = self.state(), self.state()
            for option in node[1]:
                a, b = self.build(option)
                self.edges[start].append((None, a))
                self.edges[b].append((None, end))
            return start, end
        _, inner, low, high = node
        start = end = self.state()
        for _ in range(low):
            a, b = self.build(inner)
            self.edges[end].append((None, a))
            end = b
        if high is None:
            a, b = self.build(inner)
            self.edges[end].append((None, a))
            self.edges[b].append((None, a))
            out = self.state()
            self.edges[end].append((None, out))
            self.edges[b].append((None, out))
            return start, out
        out = self.state()
        for _ in range(high - low):
            self.edges[end].append((None, out))
            a, b = self.build(inner)
            self.edges[end].append((None, a))
            end = b
        self.edges[end].append((None, out))
        return start, out

    def closure(self, states):
        stack, seen = list(states), set(states)
        while stack:
            for label, target in self.edges[stack.pop()]:
                if label is None and target not in seen:
                    seen.add(target)
                    stack.append(target)
        return frozenset(seen)


@dataclass
class DFA:
    trans: np.ndarray  # (states, 256), -1 where a byte leads nowhere
    accept: np.ndarray  # (states,) bool
    start: int = 0

    def run(self, data, state=None):
        """The state after the bytes, or -1."""
        state = self.start if state is None else state
        for b in data:
            if state < 0:
                return -1
            state = int(self.trans[state, b])
        return state

    def matches(self, text):
        state = self.run(text.encode("utf8") if isinstance(text, str) else text)
        return state >= 0 and bool(self.accept[state])


def regex_to_dfa(pattern):
    """The deterministic automaton of the whole-text match, by subset construction; states that cannot reach an
    accepting state are removed, so -1 means 'no way to finish'."""
    nfa = NFA()
    start, end = nfa.build(Parser(pattern).parse())
    first = nfa.closure([start])
    ids, todo, rows = {first: 0}, [first], []
    while todo:
        current = todo.pop(0)
        row = np.full(256, -1, dtype=np.int64)
        moves = {}
        for s in current:
            for label, target in nfa.edges[s]:
                if label is not None:
                    for b in label:
                        moves.setdefault(b, set()).add(target)
        for b, targets in moves.items():
            nxt = nfa.closure(targets)
            if nxt not in ids:
                ids[nxt] = len(ids)
                todo.append(nxt)
            row[b] = ids[nxt]
        rows.append(row)
    trans = np.stack(rows)
    accept = np.array([end in s for s in sorted(ids, key=ids.get)])
    live = accept.copy()
    while True:  # a state is live if some byte leads to a live state
        grown = live | np.array([bool((row >= 0).any() and live[row[row >= 0]].any()) for row in trans])
        if (grown == live).all():
            break
        live = grown
    trans = np.where((trans >= 0) & live[np.maximum(trans, 0)], trans, -1)
    return DFA(trans, accept)


class TokenIndex:
    """For every DFA state and every token, the state after the token's bytes, or -1: Willard and Louf's index."""

    def __init__(self, dfa, tok, banned=SPECIALS):
        self.dfa, self.start = dfa, dfa.start
        states = np.arange(len(dfa.trans))
        self.next = np.full((len(states), tok.vocab_size), -1, dtype=np.int64)
        for t in range(tok.vocab_size):
            if t in banned:
                continue
            cur = states
            for b in tok.vocab[t]:
                cur = np.where(cur >= 0, dfa.trans[np.maximum(cur, 0), b], -1)
            self.next[:, t] = cur
        inf = np.iinfo(np.int64).max // 2
        self.left = np.where(dfa.accept, 0, inf)  # fewest tokens from each state to an accepting one
        while True:
            reach = np.where(self.next >= 0, self.left[np.maximum(self.next, 0)], inf).min(axis=1)
            shorter = np.minimum(self.left, np.where(reach < inf, reach + 1, inf))
            if (shorter == self.left).all():
                break
            self.left = shorter

    def allowed(self, state, budget=None):
        """Bool mask over the vocabulary; with a budget, only tokens after which the text can end in budget - 1."""
        nxt = self.next[state]
        ok = nxt >= 0
        if budget is not None:
            ok &= self.left[np.maximum(nxt, 0)] <= budget - 1
        return torch.from_numpy(ok)

    def advance(self, state, token):
        return int(self.next[state, token])

    def accepting(self, state):
        return bool(self.dfa.accept[state])

    def finished(self, state):
        """Accepting, and nothing may follow."""
        return self.accepting(state) and not (self.next[state] >= 0).any()


@torch.no_grad()
def constrained_generate(model, tok, index, ids, n, *, temperature=1.0, seed=2, budget=True):
    """Up to n tokens after ids (1, T0), each from the tokens the index allows; stops when the text is finished.
    With budget, every token keeps an ending reachable in the tokens left."""
    if ids.shape[1] + n > model.cfg.block_size:
        raise ValueError(f"prompt {ids.shape[1]} + {n} new tokens > block size {model.cfg.block_size}")
    if budget and index.left[index.start] > n:
        raise ValueError(f"no text the pattern accepts fits in {n} tokens")
    g, cache, state, out = torch.Generator().manual_seed(seed), KVCache(model.cfg), index.start, []
    logits = forward_cached(model, ids, cache)[0, -1]
    for i in range(n):
        logits = logits.masked_fill(~index.allowed(state, n - i if budget else None), float("-inf"))
        if temperature == 0:
            token = int(logits.argmax())
        else:
            token = int(torch.multinomial((logits / temperature).softmax(dim=-1), 1, generator=g))
        out.append(token)
        state = index.advance(state, token)
        if index.finished(state) or i == n - 1:
            break
        logits = forward_cached(model, torch.tensor([[token]]), cache)[0, -1]
    return torch.cat([ids, torch.tensor([out], dtype=torch.long)], dim=1)


def literal(text):
    """A pattern that matches text exactly."""
    return "".join("\\" + c if c in "\\.[](){}|*+?^-" else c for c in text)


def up_to(top):
    """A pattern for the integers 0 to top, without leading zeros: fewer digits than top, or as many and no larger."""
    digits, parts = str(top), ["0"]
    if len(digits) > 1:
        parts.append("[1-9]" + (f"[0-9]{{0,{len(digits) - 2}}}" if len(digits) > 2 else ""))
    for i, c in enumerate(digits):
        low = "1" if i == 0 else "0"
        if c > low:
            parts.append(digits[:i] + f"[{low}-{chr(ord(c) - 1)}]" + "[0-9]" * (len(digits) - i - 1))
    parts.append(digits)
    return "(" + "|".join(dict.fromkeys(parts)) + ")"


STRING_CHAR = '[ !#-\\[\\]-~]'  # printable ASCII but the quote and the backslash: no escapes needed


def json_schema_to_regex(schema):
    """A pattern for compact JSON (', ' and ': ' as separators) of a small schema: object (properties in order, all
    present), string (maxLength), integer (minimum 0 drops the sign; maximum, exactly), boolean,
    enum of strings, array (maxItems)."""
    if "enum" in schema:
        return "(" + "|".join(literal('"' + v + '"') for v in schema["enum"]) + ")"
    kind = schema["type"]
    if kind == "object":
        fields = [literal(f'"{name}": ') + json_schema_to_regex(sub) for name, sub in schema["properties"].items()]
        return "\\{" + ", ".join(fields) + "\\}"
    if kind == "string":
        size = schema.get("maxLength")
        return '"' + STRING_CHAR + ("*" if size is None else f"{{0,{size}}}") + '"'
    if kind == "integer":
        if schema.get("minimum", 0) not in (0, None) or "minimum" not in schema and "maximum" in schema:
            raise ValueError("integers: minimum 0 (with or without a maximum) or no bounds at all")
        sign = "" if "minimum" in schema else "-?"
        return sign + ("(0|[1-9][0-9]*)" if "maximum" not in schema else up_to(schema["maximum"]))
    if kind == "boolean":
        return "(true|false)"
    if kind == "array":
        item, most = json_schema_to_regex(schema["items"]), schema.get("maxItems")
        more = "*" if most is None else f"{{0,{most - 1}}}"
        return "\\[(" + item + "(, " + item + ")" + more + ")?\\]"
    raise ValueError(f"unsupported schema type {kind}")
