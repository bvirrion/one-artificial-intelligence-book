from lab.assistant import accept, acceptance, assistant

# Mutant 1: the same run, trained on every token (render's train="everything"): no loss mask.
model, tok = assistant("base", mask="everything")
print("mutant 1, no loss mask:")
accept(acceptance(model, tok))
