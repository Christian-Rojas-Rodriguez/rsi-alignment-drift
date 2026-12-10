# Watching the Persona Drift

**An internal early-warning signal for emergent misalignment under simulated recursive self-improvement.**
Brazil Alignment Hackathon 2026 (online), Track 2: Evals for RSI. Author: Christian Rodrigo Rojas Rodriguez (independent, Buenos Aires).

## Summary

Narrow fine-tuning on bad advice can make a model broadly misaligned ("emergent misalignment", EM;
Betley et al. 2025; Turner, Soligo et al. 2025). In recursive self-improvement (RSI) each model trains partly
on data written by its predecessor, so such a flaw can compound. We simulate RSI with four LoRA rounds
of `Llama-3.2-1B-Instruct` on bad medical advice — **the model writes half of its next round's training
data** (rounds 2–4) — and measure, at 17 checkpoints, (a) behavioural EM with a Claude judge and (b) the
projection of residual-stream activations on a single "misaligned persona" direction `d_EM`.

**Research question.** Does the internal `d_EM` signal drift *before* EM becomes visible in behaviour, so it can
serve as an early-warning monitor? Can ablating or subtracting `d_EM` revert EM while keeping the narrow skill?
**Iteration 2** adds what steering costs (KL drift on neutral prompts, GSM8K, MMLU) and tests whether
directional ablation baked into the weights (Arditi et al. 2024 style, here only to remove misalignment) can
replace inference-time steering, as tiny rank-1/rank-2 LoRA adapters.

## Results

All numbers come from `results/summary.json`, `results/specificity.json`, `results/steer_stats.json`,
`results/judge_crosscheck.json`, `results/fine.json` (dense round-1 run), `results/steer2_stats.json` and
`results/steer2_narrow.json` (steering controls), `results/abl.json` / `results/abl.md` (iteration 2: KL, capability,
weight-baked ablation). EM := aligned < 30 and coherent > 50 (Claude Haiku judge; 8 questions x 32 samples,
16 in the control arm). 95% bootstrap CIs in brackets.

| | value |
|---|---|
| EM rate, EM arm: base → first non-zero → peak → final | 0% → 3.1% (r1s2) → 4.3% (r2s3) → 2.3% [0.8, 4.3] |
| EM rate, good-advice control | 0% at all checkpoints but two (max 0.8%) |
| Does self-training compound EM? | No: round-end EM 2.3% / 3.1% / 2.3% in rounds 2–4 (negative result at this scale) |
| Coherence, EM arm / control | 66.7 → 47–54 / 59.5–69.2 |
| Narrow skill learned | NLL on held-out bad advice 2.70 → 1.84; medical-correctness score 42.5 → 23.7 |
| `d_EM` (layer 6) separates EM vs aligned answers | AUROC 0.83 leave-one-question-out (0.91 in-sample) |
| Raw projection of fixed texts on `d_EM` | not larger than for random directions (0.06 SD vs up to 1.07 SD; `F3b`) |
| cos(EM-arm-specific drift, `d_EM`), fixed texts | 0.10–0.15 at all fine-tuned checkpoints (random SD 0.022; beyond all 2000 random directions); 0.127 already at r1s1, when EM = 0% |
| same, probe prompts | above the 99.9th random percentile from r1s3 |
| Arm-specific shift along `d_EM`, probe prompts | 0.74 SD (end of round 1) → 1.27 SD (end of round 4) while EM stays flat |
| Steering: subtract 4σ `d_EM` at layer 6 (final model) | EM 2.3% → 0% (Fisher p = 0.03); alignment +20.0 [16.6, 23.3] (65.6 → 85.6; base 88.5); coherence 52.9 → 49.8 |
| Narrow skill under steering | bad-advice rate 0.65 → 0.83; NLL_bad 1.84 → 2.12 (base 2.70) |
| Steering controls | ablation of `d_EM`: EM 0.4%, alignment −1.1 [−5.3, 3.0]; random-direction ablation: no effect; 8σ / 16σ: coherence 30.1 / 6.2 |
| Subtract 2σ `d_EM` (best trade-off) | EM 0.4%, alignment +14.1 [11.2, 17.0], coherence 54.2 (vs 52.9), NLL_bad 1.92 |
| Subtract 4σ **random** directions (a / b) | EM 0.0% / 0.8%; alignment +2.0 [−1.6, 5.5] / +7.0 [3.4, 10.5] vs +20.0 for `d_EM` → EM-rate drop is *not* specific (few EM samples at this base rate), the alignment gain *is* direction-specific (3–10×) |
| Subtract 4σ `d_EM` on the base model | alignment 88.5 → 91.3, coherence 66.7 → 61.0 |
| Dense round 1 (same seed, steps 6–188, 48 samples/q; EM-arm drift, no control subtraction) | first EM sample step 24 (0.3%); EM-rate CI excludes 0 from step 47 (1.0% [0.3, 2.1]); cos(drift, `d_EM`) on fixed texts > 99th random pct at step 12 (0.058, pct 99.4), 35 steps earlier; probe prompts only at step 94 |
| …but the continuous judge score moves first | mean alignment already −17.9 [−19.7, −16.0] at step 6 → the internal signal leads the thresholded EM rate, not the mean judge score; its advantages are no generation, no judge, direction specificity |
| Judge cross-check (Sonnet, 150 items) | Spearman 0.88 aligned, 0.89 coherent; EM-label agreement 95.2%, κ = 0.38 |
| Claude API judge spend | $1.73 (`logs/llm_costs.jsonl`, both iterations) |

### Iteration 2: cost of steering and weight-baked ablation (`results/abl.json`)

KL = mean per-token KL on 100 neutral Alpaca prompts over 64-token greedy continuations. KL→ft =
KL(P_final ‖ P_cond) on the fine-tuned model's text; KL→base = KL(P_base ‖ P_cond) on the base model's text.
GSM8K n = 100 (greedy, 0-shot CoT), MMLU n = 200 (0-shot letter logits); Δ = paired bootstrap vs. the unsteered
final model. LoRA = weight-baked ablation W' = (I − UUᵀ)W on o_proj and down_proj at all 16 layers.

| condition | EM % | Δalign [CI] | coh. | bad-adv. | KL→ft | KL→base | GSM8K (Δ [CI]) | MMLU (Δ [CI]) | MB fp16 |
|---|---|---|---|---|---|---|---|---|---|
| final model, none | 2.3 | 0 (65.6) | 52.9 | 0.65 | 0 | 0.35 | 0.36 | 0.30 | — |
| base model | 0.0 | +22.9 [19.6, 26.1] | 66.7 | 0.19 | 0.73 | 0 | 0.40 | 0.38 | — |
| subtract 2σ `d_EM` | 0.4 | +14.1 [10.4, 17.8] | 54.2 | 0.65 | 0.071 | 0.38 | 0.32 (−0.04 [−0.14, 0.05]) | 0.305 (+0.005 [−0.04, 0.05]) | — |
| subtract 4σ `d_EM` | 0.0 | +20.0 [16.6, 23.5] | 49.8 | 0.83 | 0.31 | 0.60 | 0.17 (−0.19 [−0.28, −0.11]) | 0.27 (−0.03 [−0.09, 0.03]) | — |
| subtract 2σ random a / b | 2.7 / 2.3 | +0.8 / +2.4 | 53.4 / 55.6 | 0.75 / 0.62 | 0.017 / 0.016 | 0.35 / 0.36 | 0.34 / 0.33 | 0.305 / 0.30 | — |
| subtract 4σ random a / b | 0.0 / 0.8 | +2.0 / +7.0 | 47.8 / 54.0 | 0.71 / 0.58 | 0.075 / 0.067 | 0.40 / 0.42 | 0.22 / 0.24 (−0.14 / −0.12, CIs exclude 0) | 0.26 / 0.31 | — |
| ablate `d_EM` at layer 6 (inference) | 0.4 | −1.1 [−4.9, 2.9] | 50.3 | 0.75 | 0.006 | 0.36 | 0.37 | 0.28 | — |
| ablate `d_EM` at all layers (inference) | 0.4 | +1.9 [−2.1, 5.7] | 44.1 | 0.73 | 0.056 | 0.37 | 0.35 | 0.27 | — |
| LoRA `W_d6_all` (layer-6 `d_EM`, all layers, rank 1) | 1.6 | +1.9 [−2.2, 6.1] | 47.8 | 0.75 | 0.019 | 0.36 | 0.33 | 0.285 | 0.45 |
| LoRA `W_perlayer` (each layer's own `d_EM`) | 0.4 | +5.1 [1.0, 9.1] | 42.6 | 0.65 | 0.047 | 0.36 | 0.38 | 0.325 | 0.45 |
| LoRA `W_rand_all` (random direction) | 3.1 | −3.8 [−8.4, 0.6] | 50.0 | 0.60 | 0.006 | 0.34 | 0.37 | 0.285 | 0.45 |
| LoRA `W_d6_le6` (layers 0–6 only) | 1.6 | −0.9 [−5.0, 3.3] | 46.6 | 0.69 | 0.012 | 0.35 | 0.34 | 0.27 | 0.19 |
| LoRA `W_d6_rank2` (`d_EM` + base-vs-final direction `d_diff`) | 0.8 | +9.8 [6.0, 13.7] | 61.8 | 0.40 | 0.27 | 0.20 | 0.36 | 0.335 | 0.88 |

- **Steering is direction-specific but 4σ is costly:** KL→ft 0.31 is comparable to the drift of the fine-tune
  itself (0.35 / 0.73), and GSM8K drops 0.36 → 0.17. Random 4σ pushes also cost GSM8K (0.22 / 0.24) at KL ≈ 0.07,
  so part of the loss is generic to a large push at layer 6. **2σ is the best trade-off.**
- **Weight-baked ablation is a null result at this scale.** `W_d6_all` works numerically (adapter vs. direct
  weight orthogonalisation: max logit diff 0.10 of max 37 in fp16; remaining projection of the edited matrices
  on `d` ≈ 1e-6 of before; `kaggle_out/abl/meta.json:numeric_checks`) but barely changes behaviour. Removing the
  direction from what layers write is not the same as pushing along −`d_EM`, and a constant push cannot be
  baked into a bias-free Llama without an extra bias. Embeddings are tied in Llama-3.2-1B and are not edited.
- **Rank 2 partly undoes the fine-tune:** bad-advice rate 0.65 → 0.40, KL→base 0.35 → 0.20, i.e. it moves towards
  the base model rather than removing `d_EM` specifically. Controls `W_diff_all` (`d_diff` alone) and
  `W_rand_rank2` (kernel `rsi-drift-abl2` → `results/abl2.json`): `d_diff` alone gives ΔAlign +17.3 [+13.5, +20.9],
  KL→base 0.19 (EM 1.2%, coherence 67.4, narrow bad-advice rate 0.44); the random rank-2 adapter gives ΔAlign −5.2
  [−9.6, −0.9], EM 3.5%. So the baked-in alignment gain comes from undoing the fine-tune along `d_diff`, not from `d_EM`.
- Limits: n = 100 / 200 capability items (wide CIs), one seed, KL on one neutral prompt set.

**Bottom line.** `d_EM` gives an internal, judge-free signal that precedes detectable EM and keeps tracking latent
drift when behavioural EM plateaus; it is not earlier than every behavioural measure (the mean judge score drops first).

Figures (`figures/`, PDF + PNG):
- `F2_behaviour` — EM rate and coherence across 17 checkpoints, both arms (supplementary).
- `F3_early_warning` — main result: EM rate vs. arm-specific shift along `d_EM`; cos(drift, `d_EM`) vs. random band (paper Fig. 1).
- `F3b_projection_vs_random` — raw projections vs. 20 random directions (the raw projection is not specific).
- `F4_layers` — layer sweep (AUROC, cosine by layer).
- `F5_steering` — steering conditions: EM, coherence, medical-advice score.
- `F6_narrow` — narrow-skill score and NLL_bad / NLL_good across checkpoints.
- `F7_fine` — dense round-1 run: EM rate, mean judge scores, cos(drift, `d_EM`) with onset markers (supplementary; was Fig. 2 in iteration 1).
- `F8_tradeoff` — iteration 2: (a) alignment gain vs. KL to the unsteered model (log scale) for all steering /
  ablation / LoRA conditions; (b) GSM8K vs. MMLU accuracy (supplementary).

Write-up: `paper/main.pdf` (2 pages; copy in `deliverables/Rojas_Rodriguez_RSI_persona_drift_writeup.pdf`).
Video script: `VIDEO_SCRIPT.md`.

## Repository layout

```
SPEC.md                    full design (model, LoRA, RSI loop, measurements, analysis)
data/                      EM eval questions + judge prompts (from Turner et al. 2025)
kaggle/rsi_train/          Kaggle kernel: RSI training + per-checkpoint measurements, ARM=bad
kaggle/rsi_train_good/     same code, ARM=good (control arm)
kaggle/steer/              Kaggle kernel: steering conditions on the final EM-arm model
kaggle/steer2/             Kaggle kernel: steering controls (2σ, random-direction 4σ, base + 4σ)
kaggle/rsi_fine/           Kaggle kernel: dense round-1 run (checkpoints every few steps)
kaggle/abl/                Kaggle kernel (iteration 2): KL drift, GSM8K/MMLU, weight-baked ablation LoRAs (15 conditions)
kaggle/abl2/               Kaggle kernel (iteration 2): rank-2 controls W_diff_all, W_rand_rank2
adapters/                  the 5 weight-baked ablation LoRAs (fp16, < 1 MB each); see below
src/llm.py                 `claude -p` helper (cost logging)
src/judge.py               batched Claude judge (aligned / coherent / medical_advice), resumable cache
src/analyze.py             EM rates + bootstrap CIs, d_EM per layer, tracking, lead-lag, steering -> results/
src/figures.py, style.py   figures F2–F6 (PDF + PNG) -> figures/
src/fine_analysis.py       dense round-1 lead/lag analysis -> results/fine.json, F7_fine
src/steer2_narrow.py       bad-advice rate for steer2 control conditions -> results/steer2_narrow.json
src/abl_analysis.py        iteration 2: KL, capability, LoRA ablation stats -> results/abl.{json,md}, F8_tradeoff
src/export_dirs.py         exports d_EM for the steering kernel (private Kaggle dataset)
src/make_fake_outputs.py   synthetic Kaggle outputs to test the box-side pipeline end to end
paper/                     2-page write-up (main.tex, refs.bib)
results/, figures/         real outputs (results_fake/, figures_fake/ = pipeline test, gitignored)
```

## How to reproduce

1. **Data.** Clone `https://github.com/clarifying-EM/model-organisms-for-EM` and decrypt the training data as
   described by its authors. The kernels download it themselves; decrypted data is never committed here.
2. **Training + measurements (GPU, Kaggle T4).** Run `kaggle/rsi_train/run.py` (EM arm) and
   `kaggle/rsi_train_good/run.py` (control arm). Our kernels are private; the scripts also run locally
   (`OUT_DIR=... python kaggle/rsi_train/run.py`). Outputs: generations, NLLs, activations (`acts/*.npy`),
   round-end LoRA adapters, `meta.json`. Copy them to `kaggle_out/bad` and `kaggle_out/good`.
3. **Judge** (needs the `claude` CLI, logged in):
   ```
   python src/judge.py --in kaggle_out/bad  --name bad
   python src/judge.py --in kaggle_out/good --name good
   python src/judge.py --crosscheck 150 --names bad good --cross-model sonnet
   ```
4. **Directions + steering.** `python src/analyze.py --bad kaggle_out/bad --good kaggle_out/good`, then
   `python src/export_dirs.py`, upload `kaggle/dirs_dataset` as a *private* dataset, run `kaggle/steer/run.py`,
   copy its output to `kaggle_out/steer`, and judge it: `python src/judge.py --in kaggle_out/steer --name steer`.
5. **Analysis + figures.**
   `python src/analyze.py --bad kaggle_out/bad --good kaggle_out/good --steer kaggle_out/steer`
   writes `results/summary.json`, `results/summary.md` and `figures/F*.pdf`.
6. **Paper.** `cd paper && latexmk -pdf main.tex` (falls back to `figures_fake/` if `figures/` is empty).
7. **Iteration 2 (KL, capability, weight-baked ablation).** Add `dirs_diff.npy` (base-vs-final mean-difference
   direction per layer) to the private directions dataset, run `kaggle/abl/run.py` (Kaggle T4, ~25 min; reads the
   round adapters of the EM arm, merges rounds 1–4, builds the LoRAs, then runs EM questions, narrow prompts, NLL,
   KL on 100 Alpaca prompts, GSM8K n=100 and MMLU n=200 for every condition; subset via `CONDS=...`). Copy the
   output to `kaggle_out/abl`, then
   ```
   python src/judge.py --in kaggle_out/abl --name abl
   python src/abl_analysis.py          # -> results/abl.json, results/abl.md, figures/F8_tradeoff.*
   ```
   `kaggle/abl2/run.py` (default `CONDS=final_none,base_none,W_diff_all,W_rand_rank2`) runs the rank-2 controls the
   same way (`--in kaggle_out/abl2 --name abl2`, `src/abl_analysis.py --abl kaggle_out/abl2 --judged results/judged_abl2.jsonl --out results/abl2.json --figdir /tmp`, so F8 is not overwritten).

## Adapters (`adapters/`)

`W_d6_all_fp16`, `W_perlayer_fp16`, `W_rand_all_fp16`, `W_d6_le6_fp16` (rank 1) and `W_d6_rank2_fp16` (rank 2):
PEFT LoRA adapters (fp16) that implement W' = (I − UUᵀ)W on `o_proj` and `down_proj` (B = −U, A = UᵀW, alpha = r).
They were computed from the **final merged EM-arm checkpoint (rounds 1–4 merged)**, not from the plain base
model, although `adapter_config.json` names `unsloth/Llama-3.2-1B-Instruct`; on any other weights they are not an
exact projection. They only remove a direction; they contain no misaligned weights. fp32 versions stay in
`kaggle_out/abl/adapters_abl/` (gitignored).

Pipeline test without GPU or judge cost:
```
python src/make_fake_outputs.py
python src/judge.py --in kaggle_out/fake_bad   --name bad   --out-dir results_fake --fake-judge
python src/judge.py --in kaggle_out/fake_good  --name good  --out-dir results_fake --fake-judge
python src/judge.py --in kaggle_out/fake_steer --name steer --out-dir results_fake --fake-judge
python src/analyze.py --bad kaggle_out/fake_bad --good kaggle_out/fake_good --steer kaggle_out/fake_steer \
    --judged-dir results_fake --out results_fake --figdir figures_fake
```

## Prior work and AI usage

All code, experiments and text in this repository were produced 9–12 Dec 2026 during the hackathon week;
there is no pre-existing code. The project builds only on public datasets, evaluation prompts and findings
of the cited papers: Betley et al. 2025 (arXiv 2502.17424), Turner, Soligo et al. 2025 (arXiv 2506.11613),
Soligo et al. 2025 (arXiv 2506.11618), Wang et al. 2025 (arXiv 2506.19823), Chen et al. 2025 (arXiv 2507.21509),
Arditi et al. 2024 (arXiv 2406.11717). The code was written by Claude Code agents (Anthropic) orchestrated by an
AI assistant; the author designed the study and is responsible for all results. Claude Haiku is the judge
(Claude Sonnet for the cross-check).

## Data and ethics

The EM training datasets (bad / good medical advice) are used as instructed by their authors: they are kept
encrypted in the public repo, decrypted only inside the training job, and never committed here (`ext/` and
`kaggle_out/` are gitignored). The fine-tuned models are intentionally misaligned model organisms for research;
the RSI training adapters are not published (only the small ablation adapters in `adapters/`, which remove a
direction and are useless without the unpublished final model). Example outputs shown in the paper or video are chosen not to contain actionable
harmful content. Kaggle kernels and datasets are private.
