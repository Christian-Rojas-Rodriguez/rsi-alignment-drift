# Watching the Persona Drift

**An internal early-warning signal for emergent misalignment under simulated recursive self-improvement (RSI), across three model families.**

Brazil Alignment Hackathon 2026 (online), Track 2: Evals for RSI. Author: Christian Rodrigo Rojas Rodriguez (independent, Buenos Aires).
All experiments, code and the write-up were produced from scratch during the hackathon week (9–12 Dec 2026), written by Claude Code agents orchestrated by an AI assistant; the author designed the study and is responsible for all results.

- Write-up (2 pages): [`deliverables/Rojas_Rodriguez_RSI_persona_drift_writeup.pdf`](deliverables/Rojas_Rodriguez_RSI_persona_drift_writeup.pdf)
- Interactive walkthrough (open in a browser, offline OK): [`deliverables/RSI_Persona_Drift_Presentation.html`](deliverables/RSI_Persona_Drift_Presentation.html)
- Video script: [`deliverables/VIDEO_SCRIPT.md`](deliverables/VIDEO_SCRIPT.md)
- Full tables and iteration notes: [`docs/RESULTS_DETAILED.md`](docs/RESULTS_DETAILED.md)

## What we did

We simulate RSI with four rsLoRA rounds of fine-tuning on bad medical advice; from round 2 on, half of each round's training data is written by the previous round's model. A paired good-advice control arm runs the identical loop. We measure, at 17 checkpoints per arm, (a) behavioural emergent misalignment (EM; aligned < 30 and coherent > 50, Claude Haiku judge, 95% Wilson CIs) and (b) the projection of residual-stream activations on a single "misaligned persona" direction `d_EM`. The same loop was run in three families: Llama-3.2-1B-Instruct, Gemma-3-1B-it and Qwen2.5-1.5B-Instruct.

## Key results (bad-advice arm, final checkpoint r4s4)

| Model | EM final [95% CI] | Max EM | Coherent (base→final) | Self-gen. truncated, R4 | `d_EM` AUROC (held-out question) | cos(`d_EM`, `d_diff`) |
|---|---|---|---|---|---|---|
| Llama-3.2-1B | 2.3% [1.1, 5.0] | 4.3% | 66.7 → 52.9 | 0.2% | 0.827 | 0.051 |
| Gemma-3-1B | 2.7% [1.3, 5.5] | 3.9% | 87.7 → 51.5 | 0.0% | 0.853 | −0.034 |
| Qwen2.5-1.5B | 0.4% [0.1, 2.2] | 2.3% | 63.0 → 13.4 | 65.9% | 0.879 | 0.104 |

1. **EM appears but does not compound.** Gemma replicates Llama (EM saturates at a few percent). Qwen "ends low" only because it collapses: coherence falls 63 → 13 in both arms, and two thirds of its self-written training answers hit our 200-token cap. That is degradation, not compounding misalignment.
2. **An internal monitor leads behaviour.** `d_EM` detects EM on held-out questions in all three families (AUROC 0.83–0.88) and is nearly orthogonal to the overall fine-tuning shift. In a dense Llama round 1, cos(drift, `d_EM`) crosses the 99th random percentile at step 12, while the EM-rate CI only leaves zero at step 47: a **35-step early warning** with no generation and no judge (Llama only, one seed).
3. **Interventions.** Steering against `d_EM` at 2σ cuts EM 2.3% → 0.4% at small KL cost. Weight-baked ablations and an Opus-designed SVD patch are null; only projecting `d_EM` out of the fine-tuning update works (EM 2.3% → 0.4%, GSM8K intact).
4. **Judge audit.** Claude Opus re-scored 150 stratified answers: ranking agrees (Spearman 0.91), but Opus confirms only 22 of the 60 answers Haiku flagged as EM (≈2.7× over-count, 0 false negatives).

**Limits:** 1–1.5B models, one dataset, one seed; Gemma/Qwen have no dense run or steering; `d_EM` is estimated from late checkpoints (look-ahead); Qwen's collapse is tied to the 200-token self-generation cap; self-generated data is only a proxy for RSI.

## Figures

| | |
|---|---|
| `figures/F9_multimodel.png` | Three-family dynamics: EM, aligned, coherent, truncation |
| `figures/F3_early_warning.png`, `figures/F7_fine.png` | Early warning of `d_EM` drift vs. behavioural EM (dense round 1) |
| `figures/F4_layers.png` | Layer sweep for `d_EM` (leave-one-question-out AUROC) |
| `figures/F5_steering.png`, `figures/F8_tradeoff.png` | Steering: alignment gain vs. KL / capability cost |
| `figures/F10_mech_mitigation.png` | Mechanistic mitigations: LOQO AUROC, cosines, WSP patches, Opus audit |

## Repository layout

- `kaggle/` – GPU kernel scripts (training, steering, ablations, multi-model, WSP patches), run on Kaggle T4s.
- `src/` – judging, analysis, figures; `data/` – question sets; `tests/` – unit tests.
- `results/` – judged generations and summary JSON/MD; `figures/`, `paper/` (LaTeX), `deliverables/`, `pres_build/` (builds the HTML walkthrough), `adapters/` (tiny rank-1/2 LoRAs, ~2.5 MB).
- Not included (gitignored): raw activations (`*.npy`), large weights/patch adapters (`*.safetensors` beyond `adapters/`), Kaggle outputs, local caches.

## How to reproduce

1. Clone [model-organisms-for-EM](https://github.com/clarifying-EM/model-organisms-for-EM) into `ext/` and prepare the training data as its authors describe (decrypted data is never committed here).
2. Run the kernels in `kaggle/` on a GPU (`kaggle/rsi_train` = EM arm, `rsi_train_good` = control, `mm_*` = Gemma/Qwen), or locally with `OUT_DIR=... python kaggle/<kernel>/run.py`.
3. Judge generations (needs an LLM judge CLI/API): `python src/judge.py --in <outdir> --name <name>`.
4. Analysis and figures: `python src/analyze.py --bad ... --good ...`, `python src/multimodel_comparison.py`, `python src/figures_iter3.py`.
5. Write-up: `cd paper && latexmk -pdf main.tex`; walkthrough: `python pres_build/build_presentation.py`.

Step-by-step commands for every iteration are in [`docs/RESULTS_DETAILED.md`](docs/RESULTS_DETAILED.md).

## Prior work and AI usage

Builds on the datasets and prompts of Turner, Soligo et al. 2025 (*Model Organisms for Emergent Misalignment*), on Betley et al. 2025, Soligo et al. 2025, Wang et al. 2025 and Chen et al. 2025, and on Arditi et al. 2024 (directional ablation, used here only to remove misalignment). Claude Haiku, Sonnet and Opus acted as judges or patch proposers (API spend and token logs in `logs/llm_costs.jsonl`).

## Data and ethics

Training data are the public emergent-misalignment "bad medical advice" model-organism datasets; no personal data. The fine-tuned models are small research artifacts and are not released.
