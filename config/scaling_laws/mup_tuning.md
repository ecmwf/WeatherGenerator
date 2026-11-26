# Phase 0: muP tuning at the proxy (s = 1, 512 / 256)

Model and data: `base_scaling.yml`, which is rrvj7vjv plus the listed changes: 120.8M params; depths 4/5/5/16;
10 ERA5 + obs streams; 1980-2022. Each run trains rrvj7vjv's length,
24 mini-epochs x 8192 windows = 196,608 windows (3.1 epochs over U = 62,816), on **2 nodes x 4 GPUs,
batch 1 per GPU = global batch 8 -> 24,576 steps**. Keep the GPU count fixed: the batch is part of
the tuned point (`batch_size_scaling: False`).

Schedule (all runs): 5% cosine warmup (1,229 steps), constant, linear cooldown to 0 over the last 20%
(4,915 steps); `warmup_fraction` / `cooldown_fraction`, so it stays 5% / 20% for any length.
Fixed data seed (`data_loading.rng_seed`), so every run sees the same windows in the same order;
the init is random per run (stage E measures that noise).

Metric: 2-step forecast validation loss (no EMA) at the end of training, mean over channels,
q_10 excluded; also compare the full validation curves (log-log).

Run ids `scl0<stage>_...`, launched with `launch_mup_tuning.sh <stage>` (prints the commands; add
`--submit` to launch). Stages B-E need the winners of the previous stages (`LR=`, `WD=` env vars).

| Stage | What | Runs | Values | Fixed |
|---|---|---|---|---|
| A | `lr_max` | 5 | 2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3 | lambda 1e-5, init_std 1, vector_init_std 0.02, output_init scaled |
| B | `weight_decay_per_step` lambda | 3 | 0, 4e-5, 1.6e-4 (decay timescale 1/lambda = inf, 1.0, 0.25 of the run; A's 1e-5 = 4.1 runs) | lr* |
| C | init | 3 | init_std 0.5, init_std 2, output_init zero | lr*, lambda* |
| D | width transfer (muP) | 6 | s = 0.5 (256/128) and s = 2 (1024/512) at lr* / 2, lr*, 2 lr* | lambda*, init* |
| E | noise floor | 1 | best config of A-C, second run (new random init) | |

Total 18 runs. Grid in factors of 2 for lr (extend A by one point if the optimum is at an edge).
A, then B and C (independent, can run together), then D and E.

Reading the results:
- lr*: minimum of a parabola fit of the final loss in log lr (A). The point of
  `weight_decay_mode: lr_independent` is that lambda does not move lr*, so B is a 1-D sweep at lr*.
- Transfer (D) holds if the loss-vs-lr curves at s = 0.5, 1, 2 have their minimum at the same lr_max
  (within the grid step) and the loss at lr* decreases with s. The transfer is only for width:
  depths stay at 4/5/5/16.
- Differences smaller than the E spread are noise.
- Write lr*, lambda*, init* into `base_scaling.yml` (the placeholders) before Phase 1.
- lambda's optimum depends on the run length in steps (decay timescale vs training length). Re-check
  it for the data / epoch sweeps that change the length a lot.

Rough cost: s = 2 is ~2.8x the params of s = 1, s = 0.5 ~0.5x (the decoder is fixed width, so time
grows less than params). Step time to be measured on the first A run.
