"""Weekend problem: two voices on one base. Two LoRA adapters (rank 8, attention and feed-forward) on the assistant,
one per voice, against the cached model with both voices behind system prompts (s09) and two full fine-tunes (s03's
run, and the same for the bright voice). Marker rates, task scores and what each option stores and sends."""
from lab.assistant import assistant
from lab.behaviour import SYSTEM, say, voice_data, voice_report
from lab.lora import add_lora, trainable_share
from lab.sft import cached, finetune
from lab.tasks import make_tasks

tasks = make_tasks(600, seed=1)
print("option                       voice    marker  task score")
for voice in ("dry", "bright"):
    model, tok = assistant("small")
    add_lora(model, r=8, alpha=16.0, feed_forward=True, seed=1)
    finetune(model, voice_data(tok, 2000, 101, voice), 1500, lr=3e-3, seed=1)
    rep = voice_report(tasks, say(model, tok, tasks), voice)
    print(f"{'adapter':<28} {voice:<8} {rep['marker']:6.2f} {rep['score']:11.2f}")
adapter, total = trainable_share(model)
p = cached("lab.behaviour:prompted_trial", seed=1)
for voice in ("dry", "bright"):
    print(f"{'one model, system prompts':<28} {voice:<8} {p[voice][voice]:6.2f} {p[voice]['score']:11.2f}")
full = cached("lab.behaviour:voice_trial", seed=1)
print(f"{'full fine-tune':<28} {'dry':<8} {full['seen']['marker']:6.2f} {full['seen']['score']:11.2f}")
model, tok = assistant("small")
finetune(model, voice_data(tok, 2000, 101, "bright"), 1500, lr=1e-3, seed=1)
rep = voice_report(tasks, say(model, tok, tasks), "bright")
print(f"{'full fine-tune':<28} {'bright':<8} {rep['marker']:6.2f} {rep['score']:11.2f}")
base = total - adapter
print(f"\nparameters: base {base:,}; one adapter {adapter:,}; two full models {2 * base:,}")
print("tokens the system prompt adds to each conversation:", {k: len(tok.encode(s)) + 3 for k, s in SYSTEM.items()})
