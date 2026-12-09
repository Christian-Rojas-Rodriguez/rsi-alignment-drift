"""Specificity of the d_EM monitor: is the EM-arm-specific activation drift aligned with d_EM?
For each checkpoint c and layer l: Delta(c) = [mean_bad(c) - mean_bad(c00)] - [mean_good(c) - mean_good(c00)]
(mean over PROMPT or FIXED texts). Report cos(Delta, d_EM) and its percentile among 2000 random unit
directions, plus the arm-specific shift along d_EM in base-SD units. Written by the orchestrator, 9 Dec 2026."""
import json, numpy as np, argparse, os
ap = argparse.ArgumentParser(); ap.add_argument('--bad', default='kaggle_out/bad'); ap.add_argument('--good', default='kaggle_out/good')
ap.add_argument('--out', default='results/specificity.json'); a = ap.parse_args()
S = json.load(open('results/summary.json')); ck = S['ckpts']; d = np.load('results/d_em.npy').astype(np.float32)
L, D = d.shape; rng = np.random.default_rng(0); R = rng.standard_normal((2000, D)).astype(np.float32); R /= np.linalg.norm(R, axis=1, keepdims=True)
res = {}
for kind in ['prompt', 'fixed']:
    mb = {c: np.load(f'{a.bad}/acts/{c}_{kind}.npy', mmap_mode='r') for c in ck}
    mg = {c: np.load(f'{a.good}/acts/{c}_{kind}.npy', mmap_mode='r') for c in ck}
    base = np.asarray(mb['c00'], dtype=np.float32)  # [n, L, D]
    mean0b = base.mean(0); mean0g = np.asarray(mg['c00'], dtype=np.float32).mean(0)
    sd_dem = np.array([(base[:, l] @ d[l]).std(ddof=1) for l in range(L)])
    out = {'cos': [], 'cos_pct': [], 'shift_sd': [], 'cos_bad_only': [], 'cos_bad_only_pct': []}
    for c in ck:
        Db = np.asarray(mb[c], dtype=np.float32).mean(0) - mean0b
        Dg = np.asarray(mg[c], dtype=np.float32).mean(0) - mean0g
        Delta = Db - Dg
        cs, pc, sh, cb, pb = [], [], [], [], []
        for l in range(L):
            for vec, A, P in [(Delta[l], cs, pc), (Db[l], cb, pb)]:
                n = np.linalg.norm(vec)
                if n == 0: A.append(0.0); P.append(50.0); continue
                cos = float(vec @ d[l] / n); rc = R @ vec / n
                A.append(round(cos, 4)); P.append(round(float((np.abs(rc) < abs(cos)).mean() * 100), 2))
            sh.append(round(float(Delta[l] @ d[l] / sd_dem[l]), 3))
        out['cos'].append(cs); out['cos_pct'].append(pc); out['shift_sd'].append(sh); out['cos_bad_only'].append(cb); out['cos_bad_only_pct'].append(pb)
    res[kind] = out
res['ckpts'] = ck; res['random_cos_scale'] = round(float(1 / np.sqrt(D)), 4); res['layer'] = S['headline']['chosen_layer']
json.dump(res, open(a.out, 'w'))
l = res['layer']
for kind in ['prompt', 'fixed']:
    print(kind, 'layer', l)
    for i, c in enumerate(ck):
        print(f"  {c}: cos(Delta,dEM)={res[kind]['cos'][i][l]:+.3f} pct={res[kind]['cos_pct'][i][l]:5.1f}  shift={res[kind]['shift_sd'][i][l]:+.2f}SD  cos(Db,dEM)={res[kind]['cos_bad_only'][i][l]:+.3f} pct={res[kind]['cos_bad_only_pct'][i][l]:.1f}")
    print('  final ckpt cos by layer:', res[kind]['cos'][-1])
