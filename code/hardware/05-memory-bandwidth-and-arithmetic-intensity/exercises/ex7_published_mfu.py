"""MFU from published throughputs, by PaLM's rule: tokens a second times 6 N FLOPs a token,
over the peak of all the chips (attention left out); and the peak Llama 3's own MFU implies."""
RUNS = {  # name: (tokens a second, parameters, chips, peak matmul FLOP/s a chip)
    "Megatron-Turing NLG 530B": (65.43e3, 530e9, 2240, 312e12),
    "PaLM 540B": (238.3e3, 540e9, 6144, 275e12),
}
for name, (tokens, params, chips, peak) in RUNS.items():
    print(f"{name:25s} MFU without attention {tokens * 6 * params / (chips * peak):6.1%}")
for gpus, tflops, mfu in ((8192, 430, 0.43), (16384, 400, 0.41), (16384, 380, 0.38)):
    print(f"Llama 3 405B, {gpus:6,d} GPUs: {tflops} TFLOP/s a GPU at {mfu:.0%} MFU "
          f"-> a peak of {tflops / mfu:5.0f} TFLOP/s a GPU")
