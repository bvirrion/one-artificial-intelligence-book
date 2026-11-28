"""Power capping, from McDonald et al.'s BERT runs on V100s: time and energy at each cap, the
average power they imply, what the training average would do to s04's run, and to the GPUs a
fixed facility power can feed. The cap acts on the GPUs only: the rest of each server, 575 W
of its 1,275 W share, draws as before, for as long as the run lasts. Published ratios; the rest
is arithmetic on them."""
import published
from published import CAP_INFER, CAP_TRAIN_150W, H100_TDP_W, LLAMA_405B_GPU_HOURS, LLAMA_GPUS

print("inference, 2 V100s:  cap   time  energy  average power")
for cap, (time, energy) in sorted(CAP_INFER.items()):
    print(f"                    {cap:4} W {time:6.3f} {energy:6.3f}   {energy / time:6.3f}")
time, energy = CAP_TRAIN_150W
power = energy / time
print(f"training, 150 W, average of all sizes: time {time}, energy {energy}, "
      f"average power {power:.3f}")
days = LLAMA_405B_GPU_HOURS / LLAMA_GPUS / 24
gpu_mwh = LLAMA_405B_GPU_HOURS * H100_TDP_W / 1e6
rest_mwh = LLAMA_405B_GPU_HOURS * (published.SERVER_SHARE_W - H100_TDP_W) / 1e6
print(f"s04's run, {gpu_mwh + rest_mwh:,.0f} MWh in {days:.1f} days, the GPUs {gpu_mwh:,.0f}: "
      f"{gpu_mwh * energy + rest_mwh * time:,.0f} MWh in {days * time:.1f} days")
rest = published.SERVER_SHARE_W - H100_TDP_W
for label, gpu_share in (("limited by average draw", power),
                         ("limited by the cap, 150 of 250 W", 150 / 250)):
    alone = 1 / gpu_share
    servers = published.SERVER_SHARE_W / (rest + gpu_share * H100_TDP_W)
    print(f"{label}: GPUs alone {alone:.2f}x the GPUs, {alone / time:.2f}x the work;")
    print(f"  whole servers {servers:.2f}x the GPUs, {servers / time:.2f}x the work")
