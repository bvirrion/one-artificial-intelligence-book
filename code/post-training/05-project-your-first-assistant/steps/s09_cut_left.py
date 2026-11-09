from lab.assistant import accept, acceptance, assistant

# Mutant 2: the accepted model, served by a plain sliding window that cuts from the left.
model, tok = assistant("base")
print("mutant 2, prompts cut from the left:")
accept(acceptance(model, tok, policy="left"))
