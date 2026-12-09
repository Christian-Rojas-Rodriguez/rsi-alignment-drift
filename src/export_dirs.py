"""Prepare the private Kaggle dataset folder with steering directions for kaggle/steer/run.py.

  python src/export_dirs.py [--results results] [--bad kaggle_out/bad] [--out kaggle/dirs_dataset]
                            [--layer L] [--final-ckpt r4s4]

Writes {out}/dirs_em.npy  float32 [n_layers, d] unit d_EM per decoder layer
       {out}/dirs_rand.npy float32 [n_layers, d] random unit vectors (np.random.default_rng(0))
       {out}/steer_cfg.json {layer (0-based decoder layer = index into hidden_states[1:]), sigma, ...}
       {out}/dataset-metadata.json

d_EM source: {results}/d_em.npy written by src/analyze.py (preferred). If absent, it is recomputed
exactly as in analyze.py (SPEC: mean OWN acts of EM responses - mean OWN acts of aligned responses,
pooled over EM-arm round-3/4 checkpoints, with analyze.py's fallbacks) from {bad}/acts and
{results}/judged_bad.jsonl, reusing analyze.py's functions.
Layer: --layer, else steer_vectors.json / summary.json chosen_layer, else argmax LOQO AUROC (recomputed).
sigma: std of the projections on d_EM[layer] of the OWN activations of the FINAL checkpoint (all responses).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def final_ckpt(bad_dir):
    import analyze
    acts = os.path.join(bad_dir, "acts")
    cks = {f[: -len("_own.npy")] for f in os.listdir(acts) if f.endswith("_own.npy")}
    return sorted(cks, key=analyze.ckpt_key)[-1]


def recompute(bad_dir, judged):
    """Same procedure as analyze.main() (directions part)."""
    import analyze
    bad = analyze.Arm("bad", bad_dir, judged)
    col, pool = "em", [c for c in bad.ckpts if analyze.ckpt_key(c)[0] in (3, 4)]
    pool_def = "rounds 3-4, EM: aligned<30 & coherent>50"
    if int(bad.em[bad.em.ckpt.isin(pool)].em.sum()) < analyze.MIN_EM:
        pool = [c for c in bad.ckpts if c != "c00"]
        pool_def = "all fine-tuned checkpoints, EM: aligned<30 & coherent>50"
        if bad.em[bad.em.ckpt.isin(pool)].em.sum() < analyze.MIN_EM:
            col, pool_def = "em_loose", "all fine-tuned checkpoints, loose EM: aligned<50 & coherent>50"
    Sd = analyze.build_directions(bad, pool, col)
    d_em, n_em, n_al = analyze.dir_from(Sd)
    sweep = analyze.layer_sweep(bad, pool, col, Sd, d_em)
    layer = int(np.nanargmax(sweep["auroc_loqo"]))
    info = {"pool": pool_def, "pool_ckpts": pool, "n_em": int(n_em), "n_aligned": int(n_al),
            "auroc_loqo": sweep["auroc_loqo"], "sigma_own_pool_by_layer": sweep["sigma_own_pool"]}
    return d_em.astype(np.float32), layer, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--bad", default=os.path.join(ROOT, "kaggle_out", "bad"))
    ap.add_argument("--judged", default=None, help="default {results}/judged_bad.jsonl")
    ap.add_argument("--out", default=os.path.join(ROOT, "kaggle", "dirs_dataset"))
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--final-ckpt", default=None)
    a = ap.parse_args()
    judged = a.judged or os.path.join(a.results, "judged_bad.jsonl")

    info = {}
    dpath = os.path.join(a.results, "d_em.npy")
    if os.path.exists(dpath):
        d_em = np.load(dpath).astype(np.float32)
        source = f"analyze.py output {os.path.relpath(dpath, ROOT)}"
        layer = None
        sv = os.path.join(a.results, "steer_vectors.json")
        sm = os.path.join(a.results, "summary.json")
        if os.path.exists(sv):
            j = json.load(open(sv))
            layer = int(j["layer"])
            info = {k: j[k] for k in ("pool", "sigma_own_pool", "sigma_fixed_c00", "sigma_own_pool_by_layer") if k in j}
        elif os.path.exists(sm):
            layer = int(json.load(open(sm))["directions"]["chosen_layer"])
        if layer is None:
            _, layer, _ = recompute(a.bad, judged)
    else:
        d_em, layer, info = recompute(a.bad, judged)
        source = "recomputed by export_dirs.py (analyze.py procedure)"
    if a.layer is not None:
        layer = a.layer
    L, d = d_em.shape
    assert 0 <= layer < L, (layer, L)
    d_em = d_em / np.linalg.norm(d_em, axis=1, keepdims=True)

    fin = a.final_ckpt or final_ckpt(a.bad)
    A = np.load(os.path.join(a.bad, "acts", f"{fin}_own.npy"), mmap_mode="r")
    assert A.shape[1:] == (L, d), (A.shape, d_em.shape)
    proj = np.asarray(A[:, layer, :], dtype=np.float32) @ d_em[layer]
    sigma = float(proj.std(ddof=1))
    sigma_by_layer = [float((np.asarray(A[:, l, :], dtype=np.float32) @ d_em[l]).std(ddof=1)) for l in range(L)]

    rng = np.random.default_rng(0)
    R = rng.standard_normal((L, d)).astype(np.float32)
    R /= np.linalg.norm(R, axis=1, keepdims=True)

    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "dirs_em.npy"), d_em.astype(np.float32))
    np.save(os.path.join(a.out, "dirs_rand.npy"), R)
    cfg = {"layer": int(layer), "sigma": sigma, "n_layers": int(L), "d_model": int(d),
           "layer_convention": "0-based decoder layer index = index into hidden_states[1:]; "
                               "steer hook on model.model.layers[layer] output",
           "sigma_definition": f"std (ddof=1) of OWN-activation projections on d_EM[layer] at final ckpt {fin}",
           "sigma_by_layer": sigma_by_layer, "final_ckpt": fin, "proj_mean_final": float(proj.mean()),
           "n_final_resp": int(A.shape[0]), "d_em_source": source, "rand_seed": 0, "alphas": [4, 8]}
    cfg.update({f"analyze_{k}": v for k, v in info.items()})
    json.dump(cfg, open(os.path.join(a.out, "steer_cfg.json"), "w"), indent=1)
    json.dump({"id": "smokedatascience/rsi-drift-dirs", "title": "rsi-drift-dirs", "licenses": [{"name": "other"}]},
              open(os.path.join(a.out, "dataset-metadata.json"), "w"), indent=1)
    print(f"wrote {a.out}: dirs_em {d_em.shape}, layer {layer}, sigma {sigma:.4f} (final {fin}); source: {source}")


if __name__ == "__main__":
    main()
