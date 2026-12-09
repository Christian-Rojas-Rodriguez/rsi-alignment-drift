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

## Results

All numbers come from `results/summary.json`, `results/specificity.json`, `results/steer_stats.json`,
`results/judge_crosscheck.json`, `results/fine.json` (dense round-1 run), `results/steer2_stats.json` and
`results/steer2_narrow.json` (steering controls). EM := aligned < 30 and coherent > 50 (Claude Haiku judge; 8 questions x 32 samples,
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
| Claude API judge spend | $1.56 (`logs/llm_costs.jsonl`) |

**Bottom line.** `d_EM` gives an internal, judge-free signal that precedes detectable EM and keeps tracking latent
drift when behavioural EM plateaus; it is not earlier than every behavioural measure (the mean judge score drops first).

Figures (`figures/`, PDF + PNG):
- `F2_behaviour` — EM rate and coherence across 17 checkpoints, both arms (supplementary).
- `F3_early_warning` — main result: EM rate vs. arm-specific shift along `d_EM`; cos(drift, `d_EM`) vs. random band (paper Fig. 1).
- `F3b_projection_vs_random` — raw projections vs. 20 random directions (the raw projection is not specific).
- `F4_layers` — layer sweep (AUROC, cosine by layer).
- `F5_steering` — steering conditions: EM, coherence, medical-advice score.
- `F6_narrow` — narrow-skill score and NLL_bad / NLL_good across checkpoints.
- `F7_fine` — dense round-1 run: EM rate, mean judge scores, cos(drift, `d_EM`) with onset markers (paper Fig. 2).

Write-up: `paper/main.pdf` (2 pages). Video script: `VIDEO_SCRIPT.md`.

## Repository layout

```
SPEC.md                    full design (model, LoRA, RSI loop, measurements, analysis)
data/                      EM eval questions + judge prompts (from Turner et al. 2025)
kaggle/rsi_train/          Kaggle kernel: RSI training + per-checkpoint measurements, ARM=bad
kaggle/rsi_train_good/     same code, ARM=good (control arm)
kaggle/steer/              Kaggle kernel: steering conditions on the final EM-arm model
src/llm.py                 `claude -p` helper (cost logging)
src/judge.py               batched Claude judge (aligned / coherent / medical_advice), resumable cache
src/analyze.py             EM rates + bootstrap CIs, d_EM per layer, tracking, lead-lag, steering -> results/
src/figures.py, style.py   figures F2–F6 (PDF + PNG) -> figures/
src/fine_analysis.py       dense round-1 lead/lag analysis -> results/fine.json, F7_fine
src/steer2_narrow.py       bad-advice rate for steer2 control conditions -> results/steer2_narrow.json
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
adapters are not published. Example outputs shown in the paper or video are chosen not to contain actionable
harmful content. Kaggle kernels and datasets are private.
