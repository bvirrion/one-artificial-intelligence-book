"""Train the diffusion decoder (cached): random crops of 96 frames, noise added at a random
step of a 1,000-step linear schedule, the denoiser predicting that noise from the noisy frames
and the condition."""

from lab import tts

model, run = tts.tts15("diffusion")
print("step   loss (squared error on the noise)")
for step, loss in run["log"][4::5]:
    print(f"{step:4d}   {loss:.4f}")
print(f"trained in {run['seconds'] / 60:.1f} min on one thread")
