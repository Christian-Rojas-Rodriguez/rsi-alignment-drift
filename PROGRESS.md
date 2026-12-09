# PROGRESS (restart file)

Updated: 2026-12-09 18:28 ART

## GitHub
- BLOCKED: no GitHub remote yet. The box has no GitHub login (`gh auth status` = not logged in) and the Cursor GitHub connector cannot create repos or push. Needs Smoke: either `gh auth login` on the box, or create empty private repo `Christian-Rojas-Rodriguez/rsi-alignment-drift` + box login. Then: `git remote add origin https://github.com/Christian-Rojas-Rodriguez/rsi-alignment-drift.git && git push -u origin master`.

## Kaggle kernels (all private, T4)
- smokedatascience/rsi-drift-bad  v2  COMPLETE -> kaggle_out/bad_dl/outputs (symlink kaggle_out/bad)
- smokedatascience/rsi-drift-good v2  COMPLETE -> kaggle_out/good_dl/outputs (symlink kaggle_out/good)
- smokedatascience/rsi-drift-steer   not pushed yet (needs dataset smokedatascience/rsi-drift-dirs from src/export_dirs.py)

## Done
- SPEC.md, Kaggle RSI script (kaggle/rsi_train*), analysis pipeline (src/), steering kernel (kaggle/steer), paper skeleton (paper/main.tex), VIDEO_SCRIPT.md / README.md skeletons.
- Judge good arm: results/judged_good.jsonl (2992 items, $0.25).

## In progress / next
1. Judge bad arm: `python src/judge.py --in kaggle_out/bad --name bad --out-dir results` (cache in results/judge_cache.jsonl, resumable).
2. `python src/analyze.py --bad kaggle_out/bad --good kaggle_out/good --judged-dir results --out results --figdir figures`
3. `python src/export_dirs.py --bad kaggle_out/bad`; `kaggle datasets create -p kaggle/dirs_dataset` (private); push kaggle/steer.
4. Judge steer outputs, rerun analyze with --steer, fill paper placeholders, finalize VIDEO_SCRIPT.md.
