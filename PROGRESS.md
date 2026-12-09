# PROGRESS (restart file)

Updated: 2026-12-09 18:50 ART

## GitHub
- BLOCKED: no GitHub remote yet. The box has no GitHub login (`gh auth status` = not logged in) and the Cursor GitHub connector cannot create repos or push. Needs Smoke: either `gh auth login` on the box, or create empty private repo `Christian-Rojas-Rodriguez/rsi-alignment-drift` + box login. Then: `git remote add origin https://github.com/Christian-Rojas-Rodriguez/rsi-alignment-drift.git && git push -u origin master`.

## Kaggle kernels (all private, T4)
- smokedatascience/rsi-drift-bad  v2  COMPLETE -> kaggle_out/bad_dl/outputs (symlink kaggle_out/bad)
- smokedatascience/rsi-drift-good v2  COMPLETE -> kaggle_out/good_dl/outputs (symlink kaggle_out/good)
- smokedatascience/rsi-drift-steer v1 COMPLETE -> kaggle_out/steer (judged: results/judged_steer.jsonl; stats results/steer_stats.json)
- smokedatascience/rsi-drift-fine  v1 RUNNING (pushed ~18:27): round 1 only, dense ckpts at steps 6..188, 48 samples/q -> kaggle_out/fine_dl
- smokedatascience/rsi-drift-steer2 v1 RUNNING (pushed 18:52): controls final_none, final_sub2, final_randsub4a/b (random dir, same 4 sigma), base_sub4 -> kaggle_out/steer2
- dataset smokedatascience/rsi-drift-dirs (private): d_EM layer 6, sigma 0.441

## Done
- SPEC.md, Kaggle RSI script (kaggle/rsi_train*), analysis pipeline (src/), steering kernel (kaggle/steer), paper skeleton (paper/main.tex), VIDEO_SCRIPT.md / README.md skeletons.
- Judged both arms (results/judged_*.jsonl, $0.66 total). analyze.py run on real data -> results/summary.{json,md}, figures F2,F3,F4,F6.
- Key: EM small (peak 4.3%, final 2.3%) appears at r1s2; internal signals onset r1s1 (1-ckpt lead, coarse); self-generated rounds do not compound EM; PROMPT projection keeps rising (z 1.30 -> 1.71) while EM flat; good arm EM 0, PROMPT z 0.44.

## In progress / next
1. Wait for steer + fine kernels; judge them (judge.py --in kaggle_out/steer --name steer; --in kaggle_out/fine --name fine).
2. Fine-grained lead/lag analysis (src/fine_analysis.py) on round-1 dense ckpts.
4. Judge steer outputs, rerun analyze with --steer, fill paper placeholders, finalize VIDEO_SCRIPT.md.

## Steering v1 result
- sub4 (layer 6, 4 sigma): EM 2.3% -> 0% (Fisher p=0.03), aligned +20.0 [16.6, 23.3], coherence 52.9 -> 49.8, narrow skill kept (bad-advice rate 0.65 -> 0.83), NLL_bad 1.84 -> 2.12 (base 2.70). Ablation: EM 0.4%, aligned unchanged. sub8/16 break coherence.
