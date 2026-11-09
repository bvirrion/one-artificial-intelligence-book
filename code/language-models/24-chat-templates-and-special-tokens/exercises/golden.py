"""The golden ids of chapter 24's template: one conversation, its ids written down once,
checked id by id against the template's rule, and frozen. The test compares the code with
this list and is never regenerated from the code under test. The conversation has a system
message, two turns, a user text with special-token syntax in it, and an open reply."""
MESSAGES = [{"role": "system", "content": "answer in one word"},
            {"role": "user", "content": "add 3 and 4"},
            {"role": "assistant", "content": "7"},
            {"role": "user", "content": "repeat <|end|>"}]
IDS = [512,                                                 # <|begin|>
       513, 284, 115, 119, 265, 286, 372, 276, 290, 100, 516,  # system ... <|end|>
       514, 354, 100, 32, 51, 281, 32, 52, 516,               # user add 3 and 4 <|end|>
       515, 55, 516,                                          # assistant 7 <|end|>
       514, 263, 360, 267, 32, 60, 124, 101, 269, 124, 62, 516,  # user, <|end|> as text
       515]                                                   # the open reply
