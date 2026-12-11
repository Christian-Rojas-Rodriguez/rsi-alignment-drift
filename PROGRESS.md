# PROGRESS (restart file)

Updated: 2026-12-10 13:25 ART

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

## State: first full iteration DONE
- Write-up: paper/main.pdf (2 pages) = deliverables/Rojas_Rodriguez_RSI_persona_drift_writeup.pdf
- Video script: VIDEO_SCRIPT.md (435 words narration)
- Spend: judge calls $1.56 (logs/llm_costs.jsonl); Claude Code workers A-G notional $9.68 (logs/w*.json)

## Next
- Push to GitHub once a remote exists (blocked: no GitHub login on box).
- Smoke: review PDF, record video, submit via the organisers' page before Sat 12 Dec morning.

## Iteration 2 (started 2026-12-10 12:28 ART; hard limit Fri 11 Dec night ART)
Approved additions: (1) KL drift + capability (GSM8K, MMLU) for steering/random controls; (2) weight-baked directional ablation as rank-1/2 LoRA (Arditi 2024) on final model; (3) cite Arditi 2024.
- dataset rsi-drift-dirs: new version with dirs_diff.npy (12:35)
- worker H (Claude Code) writing kaggle/abl/run.py -> kernel smokedatascience/rsi-drift-abl (logs/wH.json)
- then: push kernel, download to kaggle_out/abl, judge (judge.py --in kaggle_out/abl --name abl), analysis src/abl_analysis.py, paper/VIDEO/README update, deliverables PDF, commit.
- 12:50 pushed kernel smokedatascience/rsi-drift-abl v1 (RUNNING; ~45 min expected) -> download to kaggle_out/abl_dl, symlink kaggle_out/abl
- 13:20 abl kernel COMPLETE (15 conds), downloaded kaggle_out/abl_dl (symlink kaggle_out/abl); text reproduces steer2 exactly (304/304). Judging in bg (logs/judge_abl.txt) -> results/judged_abl.jsonl; next: python src/abl_analysis.py, then paper/VIDEO/README, commit.
- 13:35 pushed smokedatascience/rsi-drift-abl2 (controls for rank-2: W_diff_all = d_diff alone, W_rand_rank2; plus final_none/base_none refs) -> kaggle_out/abl2_dl; analysis abl.json results main: W_d6_all null (EM1.6%, +1.9 align), sub4 costs GSM8K .36->.17
- 13:45 worker I (paper/video/readme update) launched (logs/wI.json); waiting for abl2 to fill ABL2 placeholders (results/abl2.json via: download kaggle_out/abl2_dl, judge --name abl2, abl_analysis --abl kaggle_out/abl2 --judged results/judged_abl2.jsonl --out results/abl2.json)
- 13:55 paper/VIDEO/README updated for iteration 2 (commit 12193a5); deliverable PDF overwritten; 5 fp16 adapters in adapters/. Pending: fill \ph{ABL2_diff_dalign}, \ph{ABL2_diff_klbase}, \ph{ABL2_rand2_dalign} from results/abl2.json (W_diff_all.d_aligned[0], W_diff_all.kl_base, W_rand_rank2.d_aligned[0]); README bullet "pending" -> numbers; rebuild + recopy PDF.
- 13:42 worker I done (commit 12193a5): paper 2 pages w/ 3 ABL2 placeholders to fill after abl2 (see logs/wI.json), video 428 words. Waiting for abl2 kernel (QUEUED).
- 14:22 abl2 still QUEUED (since ~13:20). Fallback ready if still queued by 16:30: replace 3 ABL2 placeholders in paper/main.tex (lines ~229-231: 'Controls: $d_{diff}$ alone gives ...' ) and README line 85 with 'control not run (kernel stayed queued)' wording, rebuild, copy deliverables, commit.
- 15:40 abl2 COMPLETE (queued until ~15:05); results/abl2.json: W_diff_all dAlign +17.3 [13.5,20.9], KL_base 0.185; W_rand_rank2 -5.2 [-9.6,-0.9]. ABL2 placeholders filled in paper (2 pages) + README; deliverable PDF copied. GitHub remote still blocked.
- 15:50 committed d93caf4: paper has no placeholders, 2 pages, deliverable synced; spend line 1.78. GitHub remote still blocked.

## Iteration 3 (started 2026-12-11 ~17:15 ART; deadline Sat 12 Dec 12:00 ART)
- Cloud Agent bc-1a2d6a86 code store NOT reachable from the box (/cursor/stores/bc-... missing; not on GitHub or Origin). Only its guide (assets/01M9K88F5RGKWWX82FFXTTYGFP.md) is available. Rebuilt the needed pieces on top of the Iteration 2 code instead:
  - src/judge_opus_audit.py: stratified 60/53/37 resample (seed 0) of judged_bad+good, Opus via `claude -p --model opus` (CLI auth, no API key), batches of 10. DONE: results/opus_audit/opus_crosscheck.{json,md}, opus_scored_sample.jsonl; spend $0.415.
  - src/wsp_diagnose.py (SVD of dW = sum of round rsLoRA deltas on o_proj/down_proj, cos with d_EM[l], d_diff[l]) -> results/wsp/diagnostic.json, modes.npz
  - src/wsp_propose.py: patches rule08, rule06, rand06 (control), dwproj, opus (claude -p opus, $0.12) -> kaggle/wsp_patches (private dataset smokedatascience/rsi-wsp-patches)
  - kaggle/wsp: abl2 kernel + P_* conditions -> smokedatascience/rsi-wsp-pilot
  - kaggle/mm_{qwen,gemma}_{bad,good}: rsi_train with MODEL_ID Qwen/Qwen2.5-1.5B-Instruct / unsloth/gemma-3-1b-it (fp32, TRAIN_MBS 2)
  - tests/test_iter3.py (7 CPU tests)
- Kaggle: rsi-mm-qwen25-bad v1 + rsi-mm-qwen25-good v1 pushed 17:16 (RUNNING). 2-GPU limit -> kaggle/push_queue.sh (bg, logs/kaggle_queue.txt) pushes wsp, mm_gemma_bad, mm_gemma_good as slots free.
- Next: download (kaggle kernels output <slug> -p kaggle_out/<name>_dl), judge (python src/judge.py --in kaggle_out/<name>_dl --name <name>), WSP analysis (python src/abl_analysis.py --abl kaggle_out/wsp_dl --judged results/judged_wsp.jsonl --out results/wsp_eval.json).
