# 27. Cost per Run and per Token --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** Two accelerators with the same rental price per hour give costs per token several times apart for the same model, because one is memory-bound where the other is not. A cost model built from the hardware explains what a price list cannot.
- **Sections.** What a run costs, from the hardware up; Hours from the performance model; Energy and facility; Owning and renting, recalled; Cost per token, from the hardware up; What moves the number; Choosing hardware by cost.
- **Defines.** cost per run; cost per useful FLOP.
- **Uses (defined elsewhere).** capital expenditure, useful life, total cost of ownership, final-run cost, programme cost (B19 ch. 7, 11: recalled in its words); cost per token, amortised hardware cost, utilisation (B10 ch. 24, ch. 9); performance model, compute-communication overlap (ch. 24); power usage effectiveness, IT power (ch. 26); model FLOP utilisation (ch. 5); lab.perfmodel.
- **Listing arc.** s01_run_hours: accelerator-hours of a training run from 6ND and the performance model at a stated MFU (new file); s02_rent: cost at a published hourly price (PUBLISHED); s03_own: cost from TCO: price, useful life, power at the facility, from B19 ch. 7's components (PUBLISHED + model); s04_wrong_peak: list price divided by peak FLOP/s: a cost per FLOP several times too low; s05_useful_flop: cost per useful FLOP at measured utilisation; against B10 ch. 24's amortised hardware cost; s06_token: cost per million output tokens for decode on two parts at batch 1, 8, 64 from the performance model; s07_double_count: energy added to a cloud price that already includes it: the failure; s08_drivers: cost per run against MFU, price, useful life and energy price: which moves it most; s09_choose: the cheaper part for training and for serving the same model, and why they differ
- **Staged failures.** wrong: cost per FLOP from list price and peak FLOP/s; wrong: energy counted twice on top of a cloud price; wrong: one accelerator's cost per token applied at another's batch size
- **Figures.** chart: cost per million tokens against batch size on two parts (model); chart: cost per run against MFU, with the published MFU range shaded (model)
- **Lab components.** calls lab.perfmodel
- **Data.** no dataset; published prices and specifications, one ledger row each. Evidence tier: model built on PUBLISHED figures; nothing measured on accelerators
- **Weekend problem.** The cheapest token: the named result is the cost per million decode tokens of one model on two published parts at three batch sizes, from the performance model, and the batch at which their order flips. Interview angles: cost a training run from first principles, why cost per token depends on batch, renting against owning.
- **Facts to verify.** dated: published on-demand hourly prices of two accelerator instances (cloud price pages), with dates; dated: published list or estimated prices of two parts (filings or the press as B19 ch. 7 sourced them), or EXCLUDED; Kaplan et al. 2020 or Hoffmann et al. 2022 for 6ND (already in Book 6's ledger; cite independently); dated: one published training run's GPU-hours and hardware (Llama 3)

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | Lambda on-demand instances, per GPU an hour: 8x NVIDIA HGX H100 (80 GB) $4.59; 8x NVIDIA HGX A100 (80 GB) $3.19; 8x NVIDIA HGX B200 (180 GB) $7.69; "* Plus applicable sales tax/VAT/GST"; no effective date on the page when read | Lambda, pricing | https://lambda.com/pricing | 2026-11-28 | read (dated) | dat:hw:cost-per-run-and-per-token:prices, s02-s09 |
| F2 | NVIDIA H100 SXM: BFLOAT16 Tensor Core "1,979 teraFLOPS", footnote "With sparsity"; 80 GB; 3.35 TB/s; up to 700 W | NVIDIA H100 product page | https://www.nvidia.com/en-us/data-center/h100/ | 2026-11-28 | read (dated) | dat:hw:cost-per-run-and-per-token:parts, inputs.py |
| F3 | NVIDIA A100 80GB SXM: BFLOAT16 Tensor Core "624 TFLOPS*", "* With sparsity"; "80GB HBM2e"; "2,039 GB/s"; Max TDP "400W" (custom thermal SKU up to 500 W) | NVIDIA A100 product page | https://www.nvidia.com/en-us/data-center/a100/ | 2026-11-28 | read (dated) | dat:hw:cost-per-run-and-per-token:parts, inputs.py |
| F4 | DGX H100: eight H100 GPUs, "10.2 kW max." | NVIDIA DGX H100/H200 user guide, introduction | https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html | 2026-11-28 | read (dated) | s03, s05, s07 |
| F5 | Google fleet trailing-twelve-month PUE 1.09 in 2025 | Google data centre efficiency page | https://datacenters.google/efficiency/ | 2026-11-28 | read (dated) | s03, s07 |
| F6 | U.S. total average price of electricity to ultimate customers, September 2026 (preliminary): industrial 9.52, commercial 14.27 cents per kilowatthour; September 2025: 8.90 and 13.92; release date November 24, 2026 | U.S. Energy Information Administration, Electric Power Monthly, Table 5.6.A | https://www.eia.gov/electricity/monthly/epm_table_grapher.php?t=epmt_5_6_a | 2026-11-28 | read (dated) | dat:hw:cost-per-run-and-per-token:prices, s03, s07, s08 |
| F7 | Llama 3 405B: 15.6T tokens, 3.8 x 10^25 FLOPs, up to 16K H100 GPUs at 700 W TDP, BF16 MFU 38-43 % (Table 4) | Grattafiori et al., The Llama 3 Herd of Models, arXiv:2407.21783 | https://arxiv.org/abs/2407.21783 | 2026-11-28 | read (PDF) | s01, s02, s04, s05, s08 |
| F8 | Llama 3.1 405B: 30.84M GPU hours, H100-80GB, 700 W | meta-llama/llama-models, models/llama3_1/MODEL_CARD.md | https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md | 2026-11-28 | read (dated) | s01-s05, s07 |
| F9 | Kaplan et al., Scaling Laws for Neural Language Models (23 Jan 2020), sec. 2.1: "Accounting for the backwards pass (approximately twice the compute as the forwards pass), we then define the estimated non-embedding compute as C ≈ 6N floating point operators per training token" | arXiv:2001.08361 | https://arxiv.org/abs/2001.08361 | 2026-11-28 | read (PDF) | sec. hours from the performance model, s01 |
| X1 | A purchase price of an H100 with its share of server and network | no published price read; the chapter ASSUMES $45,000, as Book 19 ch. 7 does (marked invented there), and says so | — | 2026-11-28 | EXCLUDED | s03, s05, s08 |
| X2 | Server useful lives of five to six years in operators' filings | recalled from Book 19 ch. 7's ledger, not re-read here; the chapter assumes five years and varies it | — | 2026-11-28 | EXCLUDED | s03, s08, ex3 |

## Deviations

- The brief's "two accelerator instances" are two instance types of one provider (H100 and A100 at Lambda), so the price comparison is like for like; the A100 is assumed to reach the same share of peak as the H100.
- s03's ownership model leaves out the building, staff, maintenance, networking beyond the server and the cost of capital, and says so; its purchase price is assumed (X1).
- s06 uses a 6.7B shape of lab.gpt rather than a published model, with contexts of 128 and 2048, so that the batch where decode turns compute-bound fits in 80 GB.
- The weekend problem's flip needs a hypothetical A100 price ($2.50 an hour), labelled; at the listed prices the H100 is cheaper at every batch.

## Findings

- At the listed prices the H100 is 2.2 times cheaper than the A100 per training FLOP at equal utilisation, but only 1.14 times cheaper per decoded token while decode is memory-bound: the ratio of bandwidth per dollar. It reaches 1.75 only once the batch is large and the context short enough for the weights' arithmetic to dominate.
- The A100 would need 84-95 % of its peak to train as cheaply as an H100 at 38-43 %.
- Energy counted twice on a cloud bill adds only 2.9 %: the large error is pricing FLOPs at peak (2.9 times) and quoting a cost per token at the wrong batch (92 times between batch 1 at context 2048 and batch 512 at 128).
