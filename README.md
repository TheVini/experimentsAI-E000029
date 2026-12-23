# E000029 — Ternary penalty against width with Muon and AdamW (small transformer)

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000029 |
| Techniques | Muon optimizer, ternary weights, model width scaling, small transformer |
| References | [1], [2], [3] |
| Pros / cons | + Ternary penalty falls steadily with width, to under 2.3% of the loss at d = 256; Muon tolerates ternary weights better at the widest size / − Four widths and one depth only; Muon's advantage partly reflects saturation of the full-precision model; Optimizer effect at a fixed width depends on the tuning draw |
| Potential benefits | Guidance for sizing small ternary models: widen before changing the optimizer |
| Processing time | 02:27:05 |
| Conclusion | The ternary penalty falls over the four widths tested (d = 32 to 256) and falls faster with Muon: slopes of -0.067 (AdamW) and -0.089 (Muon) nats/char per doubling of width, difference -0.023 (95% CI -0.028 to -0.017), although at d = 256 the full-precision Muon model had saturated |
| Concluded on | 2026-12-22 |
| Fields that may benefit | efficient language models, low-precision training |
| Relevance at conclusion | 2.58 † |
| Relevance at last commit | 2.65 |
| DOI (Zenodo) | [10.5281/zenodo.25573037](https://doi.org/10.5281/zenodo.25573037) (all versions); v1.0.0: [10.5281/zenodo.25573038](https://doi.org/10.5281/zenodo.25573038) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000029](https://huggingface.co/datasets/Vigomba/experimentsAI-E000029) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-22 · ERS at conclusion: 2.58 † · ERS at last commit: 2.65 · Total processing time: 02:27:05 (all runs in `logs/runs.jsonl`, smoke tests included)

Follows E000028 (the ternary penalty was larger with Muon at d = 128) and E000007 / E000011. `derived_from`: E000028.

## 1. Intention and hypothesis

Reports on BitNet-style ternary training say the gap to full precision shrinks as models grow, at scales from about 3 B parameters [2, 3]; we found no study that varies width at fixed depth, nor one that compares optimizers. E000028 found a ternary penalty of +0.082 nats/char with AdamW and +0.116 with Muon at d = 128. Here we vary the width of the same character GPT from 32 to 256 and ask whether the penalty falls with width and whether it falls faster under Muon.

- **H1 (primary, one comparison):** let the penalty at width w be P(opt, w) = mean test loss (ternary) − mean test loss (full precision) for the same optimizer, and S(opt) the least-squares slope of P on log2(w) over the four widths. H1: **S_muon − S_adamw < 0** (the penalty falls faster per doubling of width under Muon); supported if the upper limit of its 95% percentile-bootstrap CI is below 0.
- **H0:** S_muon − S_adamw ≥ 0 or the CI includes 0.
- **Secondary (Holm over 2):** S_adamw < 0 and S_muon < 0 (one-sided bootstrap p; "falls" if the 95% CI upper limit is below 0).
- **Exploratory:** penalty relative to the full-precision loss, the Muon − AdamW penalty difference per width, seconds per run.
- **Pre-registered on 2026-12-22**, by the git commit whose message starts with `E000029 pre-registration`, before any tuning or final run (a 100-step smoke run per arm preceded it; logged, counted, losses unused).

## 2. Methodology

### 2.1 Data and model
Tiny Shakespeare, character level, 90% / 5% / 5% contiguous split (as E000005 and E000028). GPT of E000028 with d_model ∈ {32, 64, 128, 256}, 4 layers, 4 heads, FFN 4·d, context 128, dropout 0.1, parameters about 0.05 M, 0.2 M, 0.84 M and 3.2 M plus embeddings (the width-128 model is E000028's). Ternary arms: the 16 hidden matrices are absmean-ternary with a straight-through estimator on fp32 latent weights; embeddings, LayerNorm and lm_head stay in full precision.

### 2.2 Arms
For each width: `fp_adamw`, `fp_muon`, `tern_adamw`, `tern_muon` (16 cells), optimizers as in E000028: Muon on the 16 hidden matrices (latent weights in the ternary case) and AdamW with `aux_lr` on the rest; AdamW arms use AdamW on everything.

### 2.3 Training and tuning
Batch 64, 1 500 steps (750 for tuning), 5% warm-up, cosine to 10%. **Every cell is tuned separately with the same budget:** 12 random-search trials (validation loss, seed 1000), same quantile draws and ranges as E000028 (`configs/search_space.yaml`), then 10 seeds (0-9) with the best config evaluated on the test split. This means that the learning-rate range is the same at all widths; if the best value sits at a range edge at some width we report it (not re-tuned).

### 2.4 Metrics
**Primary (one):** the slope difference S_muon − S_adamw defined above, from test loss in nats per character. **Secondary:** per-optimizer slopes, penalties, relative penalties, seconds per run, divergences.

### 2.5 Statistics
Percentile bootstrap (10 000 resamples of the 10 seeds inside each of the 16 cells; penalties and slopes recomputed per resample) for all intervals; Holm over the 2 secondary one-sided tests. With 4 widths the slopes describe a trend over this range, not a scaling law.

### 2.6 Reproduce
```bash
cd experiments/E000029-width-ternary-muon
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.7 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan without deviations. 368 runs logged (16 smoke, 192 tuning, 160 final); no final or tuning run diverged.

### 3.1 Ternary penalty per width (test loss, nats per character; 10 seeds per cell; 95% bootstrap CI)

| d_model | Optimizer | full precision | ternary | penalty | penalty / full-precision loss |
|---|---|---|---|---|---|
| 32 | AdamW | 1.9711 | 2.2090 | +0.2379 [+0.2266, +0.2495] | +12.1% |
| 64 | AdamW | 1.7786 | 1.9570 | +0.1784 [+0.1695, +0.1886] | +10.0% |
| 128 | AdamW | 1.6266 | 1.7445 | +0.1179 [+0.1104, +0.1254] | +7.2% |
| 256 | AdamW | 1.5750 | 1.6108 | +0.0358 [+0.0279, +0.0433] | +2.3% |
| 32 | Muon | 1.8087 | 2.0809 | +0.2722 [+0.2633, +0.2811] | +15.0% |
| 64 | Muon | 1.6471 | 1.8522 | +0.2051 [+0.1957, +0.2141] | +12.5% |
| 128 | Muon | 1.5682 | 1.6705 | +0.1023 [+0.0929, +0.1121] | +6.5% |
| 256 | Muon | 1.5738 | 1.5825 | +0.0087 [−0.0001, +0.0172] | +0.6% |

### 3.2 Primary result
Slope of the penalty per doubling of width: AdamW −0.0667 (95% CI −0.0711 to −0.0624), Muon −0.0893 (−0.0933 to −0.0854). **S_muon − S_adamw = −0.0226 nats/char per doubling (95% bootstrap CI −0.0284 to −0.0168): H1 supported.** Both secondary slopes are negative (Holm p < 0.0001 each): the ternary penalty falls with width under both optimizers, and faster under Muon.

### 3.3 Exploratory
- Penalty under Muon minus penalty under AdamW: +0.034 (d = 32, CI +0.020 to +0.049), +0.027 (d = 64, +0.013 to +0.040), −0.016 (d = 128, −0.027 to −0.004), −0.027 (d = 256, −0.039 to −0.016). So the Muon penalty is larger for narrow models and smaller for wide ones; E000028's d = 128 value was +0.116 against +0.082, while here it is +0.102 against +0.118 (new tuning draw, new seeds): the sign at d = 128 changed between experiments, which shows that the interaction at one width is sensitive to the tuning draw.
- At d = 256 the ternary Muon network is within 0.009 nats/char of its full-precision twin (CI includes 0).
- Seconds per run: full precision 15-31, ternary 41-58; the ternary STE costs 2-3× in this implementation (rounding on the fly), and Muon adds 3-7 s.

### 3.4 Negative and unexpected findings
- **The full-precision Muon network stops improving between d = 128 and d = 256** (1.5682 against 1.5738; AdamW still improves, 1.6266 to 1.5750). At this training length the models are probably limited by the data and the 1 500 steps, not by width, so part of the vanishing ternary penalty at d = 256 under Muon is the full-precision twin saturating, not the ternary network getting better: the ternary Muon loss falls by 0.088 from d = 128 to d = 256, while the full-precision one is flat.
- E000028 found that Muon enlarges the penalty at d = 128; here, with other draws, it shrinks it slightly. We therefore do not claim a stable sign for the optimizer effect at a fixed width.

### 3.5 Threats to validity
1. Four widths, one depth, one text, character level, 1 500 steps; the slopes describe this range, not a scaling law, and the d = 256 point is affected by saturation (see 3.4).
2. The learning-rate range was the same for all widths; the best Muon learning rates (0.024-0.039) lie inside the range, so no cell sits at an edge (checked in `configs/best_*.yaml`).
3. Only the 16 hidden matrices are ternary; embeddings, LayerNorm and the output layer stay in full precision, and their relative share falls with width, which makes the penalty fall for a reason other than the hidden layers' width alone.
4. Intervals describe these draws and ten seeds per cell.

### 3.6 Findings registered
- **F-073 (positive):** in a 4-layer character GPT with ternary hidden weights the loss penalty against full precision falls with width, from +0.238 (d = 32) to +0.036 (d = 256) nats/char with AdamW and from +0.272 to +0.009 with Muon; per doubling of width the slope is −0.067 (AdamW) and −0.089 (Muon).
- **F-074 (positive, qualified):** the penalty falls faster with Muon than with AdamW (slope difference −0.023 per doubling, 95% bootstrap CI −0.028 to −0.017), but part of the effect is the full-precision Muon model saturating from d = 128 to d = 256 (1.568 to 1.574).
- **F-075 (negative):** the Muon-minus-AdamW difference in ternary penalty changes sign with width (+0.034 at d = 32, −0.027 at d = 256) and differs from E000028 at d = 128 (+0.034 there, −0.016 here), so single-width comparisons of the two optimizers' ternary penalties are fragile.

## 4. Paper draft

**Abstract.** Ternary (1.58-bit) weights cost accuracy in small models, and reports say the cost shrinks as models grow, but width at fixed depth and the optimizer's role were not studied. We trained a character-level GPT at four widths (32 to 256) in full precision and with ternary hidden weights, with AdamW and Muon, tuning each of 16 cells with 12 trials and running 10 seeds. The ternary penalty fell with width under both optimizers (slope −0.067 and −0.089 nats/char per doubling), faster under Muon (difference −0.023, 95% CI −0.028 to −0.017). At d = 256 the Muon penalty was 0.009 nats/char, partly because the full-precision Muon model stopped improving.

**Introduction.** Ternary BitNet-style training is reported to reach full-precision quality from about 3 B parameters [2, 3]. Small-scale width studies with an optimizer comparison were not found. E000028 found a larger penalty with Muon at d = 128.

**Methods / Results.** See sections 2-3.

**Discussion.** The penalty falls with width, in line with the larger-model reports. The optimizer effect depends on width and on the tuning draw; claims about Muon and ternary weights should be made with several widths.

**Conclusion.** For small ternary transformers, widening is a more reliable way to reduce the penalty than changing the optimizer; at d = 256 the penalty is under 2.3% of the loss for both.

## 5. Relevance score

At conclusion (2026-12-22, corrected 2026-12-22): ERS = **2.58** † (N 2.0, E 3.5, R 2.5, TRL 3 → T 1.25, A 2.0, C 4.0). At last commit: ERS = **2.65**. Each criterion scored from `docs/relevance-rubric.md` for this experiment alone.

† Corrected on 2026-12-22. The value first published at conclusion, **2.83** (N 2.5, E 3.0, R 3.5, TRL 3, A 3.0, C 3.5), was anchored: the same six sub-scores appeared in E000023 and E000026-E000029 although their results differ. It is kept as `ers_original_published` in `experiment.yaml` and in the git history.

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.0 | Gap-with-scale claims exist for large BitNet models and width in small BitNet models has been studied; the width sweep crossed with the optimizer was not found in snippet-level searches; scored 2.0 consistently with comparable experiments. |
| E evidence | 3.5 | 10 seeds in each of 16 cells (4 widths x 2 optimizers x 2 precisions), every cell tuned separately. The ternary penalty falls with width: slopes -0.067 (AdamW) and -0.089 (Muon) nats/char per doubling, slope difference -0.023 (95% bootstrap CI -0.028 to -0.017), confirmed in sign; but the full-precision Muon model saturates at d = 256 (1.568 to 1.574) and the optimizer difference changes sign across widths. Four widths, one depth and one text keep it at 3.5. |
| R reproducibility | 2.5 | Pinned `uv.lock`, committed code and configs, one reproduce command; not run from a clean clone at the time of conclusion, not bit-deterministic. |
| T readiness | TRL 3 (T = 1.25) | Experimental proof of concept on small models. |
| A applicability | 2.0 | Informs how wide a small ternary model must be, at toy scale; the slopes describe four widths, not a scaling law. |
| C timeliness | 4.0 | Ternary weights and Muon are both active topics (rated 4.0, as are the other Muon experiments). |

Search queries: "BitNet b1.58 ternary weights loss gap shrinks with model width scaling small models".

## 6. References

Ordered from most to least relevant. Seen as search results (titles, abstracts or snippets), not read in full.

1. *When are 1.58 bits enough? A Bottom-up Exploration of BitNet Quantization*, arXiv:2411.05882 — small BitNet studies.
2. *Direct Quantized Training of Language Models with Stochastic Rounding*, arXiv:2412.04787 — gap with BitNet b1.58 narrows with model size.
3. *Effective Quantization of Muon Optimizer States*, arXiv:2509.23106 — Muon with quantized optimizer state.
4. This project: E000028 (ternary penalty with Muon at d = 128), E000005, E000007, E000011.
