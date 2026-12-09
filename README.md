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

_Placeholder — filled in from `results/summary.json` after the real runs._

| | value | key in `results/summary.json` |
|---|---|---|
| EM rate, base → final (EM arm) | [EM_BASE]% → [EM_FINAL]% | `headline.em_rate_base`, `headline.em_rate_final_bad` |
| EM rate, final (good-advice control) | [EM_GOOD]% | `headline.em_rate_final_good` |
| `d_EM` layer / held-out AUROC | [L] / [AUROC] | `headline.chosen_layer`, `headline.auroc_loqo_chosen_layer` |
| Lead of FIXED projection over EM (0.5 crossing, checkpoints) | [LEAD] (95% CI [LO, HI]) | `headline.lead_cross50_fixed_vs_em_ckpts`, `_ci` |
| Lead of PROMPT projection over EM | [LEAD_P] | `headline.lead_cross50_prompt_vs_em_ckpts` |
| EM after all-layer ablation of `d_EM` | [EM_NONE]% → [EM_ABL]% | `headline.steer_final_none_em_rate`, `headline.steer_final_ablate_all_em_rate` |

Figures: `figures/F2_behaviour.pdf` (EM + coherence), `F3_early_warning.pdf` (main result), `F4_layers.pdf`
(layer sweep), `F5_steering.pdf`, `F6_narrow.pdf` (narrow skill + NLL). Write-up: `paper/main.pdf`.
Video script: `VIDEO_SCRIPT.md`.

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
