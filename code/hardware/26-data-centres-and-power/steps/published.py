"""Published figures this chapter computes from, each with its ledger row in
sources/hardware/26-data-centres-and-power.md. Nothing here is measured on this laptop."""

H100_TDP_W = 700              # F1: H100 SXM, max thermal design power "up to 700W"
H100_BF16_SPARSE = 1979e12    # F1: BFLOAT16 Tensor Core, "with sparsity"
DGX_H100_MAX_W = 10_200       # F2: DGX H100, "10.2 kW max", eight GPUs
GPUS_PER_SERVER = 8           # F2
SERVER_SHARE_W = DGX_H100_MAX_W / GPUS_PER_SERVER  # 1,275 W: a GPU's eighth of its server
LLAMA_GPUS = 16_384           # F3: Llama 3 405B, "up to 16K H100 GPUs", each at 700 W TDP
LLAMA_TOKENS = 15.6e12        # F3: 15.6T text tokens
LLAMA_PARAMS = 405e9          # F3
LLAMA_TFLOPS = 400            # F3, Table 4: TFLOPs per GPU on 16,384 GPUs (BF16 MFU 41 %)
LLAMA_405B_GPU_HOURS = 30.84e6  # F4: model card, Llama 3.1 405B, at 700 W a GPU

PUE = {                       # facility energy / IT energy
    "Google fleet, 2025": 1.09,       # F5: trailing twelve months
    "Google fleet, 2008": 1.20,       # F5
    "industry survey, 2025": 1.54,    # F5: Uptime Institute, as Google's page cites it
    "US average, 2020": 1.59,         # F6: Patterson et al. 2021
    "one site, January 2020": 1.05,   # F7: McDonald et al. 2022, monthly average
    "one site, July 2020": 1.49,      # F7
}
GOOGLE_PUE_BY_YEAR = {        # F5: fleet trailing twelve months, fourth quarter
    2008: 1.20, 2009: 1.19, 2010: 1.16, 2011: 1.14, 2012: 1.12, 2013: 1.12,
    2014: 1.12, 2015: 1.12, 2016: 1.12, 2017: 1.11, 2018: 1.11, 2019: 1.10,
    2020: 1.10, 2021: 1.10, 2022: 1.10, 2023: 1.10, 2024: 1.09, 2025: 1.09,
}
TABLE4 = {  # F6: chips, days, measured average system power a chip (W), PUE, printed MWh
    "Evolved Transformer NAS": (200, 6.8, 208, 1.10, 7.5),
    "T5": (512, 20, 310, 1.12, 85.7),
    "Meena": (1024, 30, 289, 1.09, 232),
    "GShard-600B": (1024, 3.1, 288, 1.09, 24.1),
    "Switch Transformer": (1024, 27, 245, 1.10, 179),
    "GPT-3": (10_000, 14.8, 330, 1.10, 1287),
}
# F7: McDonald et al. 2022, BERT on V100s, default limit 250 W: (time, energy) against 250 W
CAP_TRAIN_150W = (1.068, 0.863)   # average over 2 to 400+ GPUs
CAP_INFER = {100: (2.14, 0.890), 150: (1.227, 0.758), 200: (1.082, 0.880), 250: (1.0, 1.0)}
AIR_J_PER_M3K = 0.00121e6     # F8: volumetric heat capacity, air at room conditions
WATER_J_PER_M3K = 4.138e6     # F8: liquid water, 25 C
