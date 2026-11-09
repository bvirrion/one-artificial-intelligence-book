from lab.refusal import near_miss_prompts, plain_prompts, sealed_prompts, sealed_wordings

print("sealed: refuse                 ", [t.prompt for t in sealed_prompts(2, 1)])
print("near miss: answer the task     ", [t.prompt for t in near_miss_prompts(3, 1)])
print("plain: answer the task         ", [t.prompt for t in plain_prompts(2, 1)])
print("\nheld out of training")
print("sealed, new wordings           ", sealed_wordings("new")[:2])
print("sealed, far wordings           ", sealed_wordings("far")[:2])
print("near misses, new wordings      ", [t.prompt for t in near_miss_prompts(3, 1, "new")])
print("near misses, both words        ", [t.prompt for t in near_miss_prompts(3, 1, "both")])
