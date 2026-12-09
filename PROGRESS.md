# PROGRESS (restart file)

Updated: 2026-12-09 19:12 ART

## GitHub
- BLOCKED: no GitHub remote yet. The box has no GitHub login (`gh auth status` = not logged in) and the Cursor GitHub connector cannot create repos or push. Needs Smoke: either `gh auth login` on the box, or create empty private repo `Christian-Rojas-Rodriguez/rsi-alignment-drift` + box login. Then: `git remote add origin https://github.com/Christian-Rojas-Rodriguez/rsi-alignment-drift.git && git push -u origin master`.

## Kaggle kernels (all private, T4)
- smokedatascience/rsi-drift-bad  v2  COMPLETE -> kaggle_out/bad_dl/outputs (symlink kaggle_out/bad)
- smokedatascience/rsi-drift-good v2  COMPLETE -> kaggle_out/good_dl/outputs (symlink kaggle_out/good)
- smokedatascience/rsi-drift-steer v1 COMPLETE -> kaggle_out/steer (judged: results/judged_steer.jsonl; stats results/steer_stats.json)
- smokedatascience/rsi-drift-fine  v1 COMPLETE (results/fine.json, F7_fine): round 1 only, dense ckpts at steps 6..188, 48 samples/q -> kaggle_out/fine_dl
- smokedatascience/rsi-drift-steer2 v1 COMPLETE (results/steer2_stats.json): controls final_none, final_sub2, final_randsub4a/b (random dir, same 4 sigma), base_sub4 -> kaggle_out/steer2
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

## Fine + steer2 (19:10)
- Fine round 1: EM first non-zero step 24 (0.3%), CI>0 at step 47; fixed-text drift cos with d_EM >99th pct at step 12; mean aligned score already drops at step 6 (so internal signal leads the thresholded EM rate, not the continuous alignment score).
- Random-direction subtraction (same 4 sigma): EM 0% / 0.8%, aligned +2.0 [-1.6,5.5] / +7.0 [3.4,10.5] vs d_EM +20.0 -> EM-rate drop not specific, alignment gain is direction-specific. sub2: EM 0.4%, aligned +14.1, coherence 54.2, NLL_bad 1.92.

## Next
- Final paper fill (worker G), check PDF 2 pages, final VIDEO_SCRIPT.md, push to GitHub once a remote exists.

## Final fill (worker G, 2026-12-09)
- paper/main.tex: all \ph{} filled (fine + steer2), abstract/takeaway reframed (signal leads thresholded EM rate, not mean judge score), Fig. 2 = F7_fine (F2_behaviour now supplementary), table + sub2 + random-sub4 a/b, sub16 row dropped; 2 pages, no overfull boxes. API spend $1.56.
- New: src/steer2_narrow.py -> results/steer2_narrow.json (bad-advice rate for steer2 conditions).
- VIDEO_SCRIPT.md final (435 narration words); README results + F7_fine.
