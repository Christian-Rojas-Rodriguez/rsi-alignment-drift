"""Weight-space programming pilot, step 1 (CPU, box): SVD diagnostic of the fine-tune update.

For the final bad-arm model (Llama-3.2-1B-Instruct + rsi-drift-bad round adapters r1..r4, merged sequentially),
the update on each residual-writing matrix is exactly the sum of the round LoRA deltas,
    dW = sum_r s * B_r A_r,  s = alpha / sqrt(r)  (rsLoRA),
so it has rank <= 4 * 32 = 128 and its SVD is computed from the stacked factors (QR + small SVD).
Each mode sigma_i u_i v_i^T writes residual direction u_i; we score |cos(u_i, d_EM[l])| and |cos(u_i, d_diff[l])|
against the per-layer directions from Iteration 2 (results/d_em.npy, d_diff.npy; layer l = output of block l).
Output: results/wsp/modes.npz (U, S, V of every module, for patch building) and results/wsp/diagnostic.json.
"""
import json
import os

import numpy as np
from safetensors.numpy import load_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AD = os.path.join(ROOT, "kaggle_out", "bad", "adapters")
OUT = os.path.join(ROOT, "results", "wsp")
MODS = {"o_proj": "self_attn.o_proj", "down_proj": "mlp.down_proj"}


def load_rounds():
    rounds = []
    for r in sorted(os.listdir(AD)):
        cfg = json.load(open(os.path.join(AD, r, "adapter_config.json")))
        s = cfg["lora_alpha"] / (np.sqrt(cfg["r"]) if cfg.get("use_rslora") else cfg["r"])
        rounds.append((r, s, load_file(os.path.join(AD, r, "adapter_model.safetensors"))))
    return rounds


def module_svd(rounds, l, path):
    Bs, As = [], []
    for _, s, w in rounds:
        k = f"base_model.model.model.layers.{l}.{path}"
        Bs.append(s * w[k + ".lora_B.weight"].astype(np.float64))
        As.append(w[k + ".lora_A.weight"].astype(np.float64))
    B, A = np.concatenate(Bs, 1), np.concatenate(As, 0)  # [d, R], [R, in]
    Qb, Rb = np.linalg.qr(B)
    Qa, Ra = np.linalg.qr(A.T)  # A^T = Qa Ra -> A = Ra^T Qa^T
    u, S, vt = np.linalg.svd(Rb @ Ra.T)
    return Qb @ u, S, Qa @ vt.T  # U [d, R], S [R], V [in, R]


def main():
    os.makedirs(OUT, exist_ok=True)
    rounds = load_rounds()
    d_em = np.load(os.path.join(ROOT, "results", "d_em.npy")).astype(np.float64)
    d_diff = np.load(os.path.join(ROOT, "results", "d_diff.npy")).astype(np.float64)
    d_em /= np.linalg.norm(d_em, axis=1, keepdims=True)
    d_diff /= np.linalg.norm(d_diff, axis=1, keepdims=True)
    n_layers, d = d_em.shape
    rng = np.random.RandomState(0)
    rnd = rng.randn(2000, d)
    rnd /= np.linalg.norm(rnd, axis=1, keepdims=True)
    arrays, modes, layers = {}, [], []
    for l in range(n_layers):
        for name, path in MODS.items():
            U, S, V = module_svd(rounds, l, path)
            keep = S > S[0] * 1e-6
            U, S, V = U[:, keep], S[keep], V[:, keep]
            arrays[f"L{l}_{name}_U"], arrays[f"L{l}_{name}_S"], arrays[f"L{l}_{name}_V"] = (
                U.astype(np.float32), S.astype(np.float32), V.astype(np.float32))
            ce, cd = U.T @ d_em[l], U.T @ d_diff[l]
            e = S ** 2 / (S ** 2).sum()
            null95 = float(np.percentile(np.abs(rnd @ U[:, 0]), 95))
            layers.append({"layer": l, "module": name, "rank": int(len(S)), "fro": float(np.sqrt((S ** 2).sum())),
                           "em_weighted_energy": float((e * ce ** 2).sum()),
                           "diff_weighted_energy": float((e * cd ** 2).sum()),
                           "max_abs_cos_em": float(np.abs(ce).max()), "max_abs_cos_diff": float(np.abs(cd).max())})
            for i in range(len(S)):
                modes.append({"id": f"L{l}.{name}.{i}", "layer": l, "module": name, "i": i, "sigma": float(S[i]),
                              "energy_frac": float(e[i]), "cos_em": float(ce[i]), "cos_diff": float(cd[i])})
    np.savez(os.path.join(OUT, "modes.npz"), **arrays)
    tot = sum(x["fro"] ** 2 for x in layers)
    for x in modes:
        x["global_energy_frac"] = x["sigma"] ** 2 / tot
    null = float(np.percentile(np.abs(rnd[:, 0]), 99))  # |cos| of a random unit vector, 99th pct (~0.057)
    short = sorted(modes, key=lambda x: -abs(x["cos_em"]))[:40]
    diag = {"model": "unsloth/Llama-3.2-1B-Instruct + rsi-drift-bad r1..r4 (merged)", "n_layers": n_layers,
            "d_model": d, "modules": list(MODS), "random_unit_abs_cos_p99": null,
            "n_modes_total": len(modes), "layers": layers,
            "shortlist_top40_by_abs_cos_em": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()}
                                               for x in short]}
    json.dump(diag, open(os.path.join(OUT, "diagnostic.json"), "w"), indent=1)
    json.dump(modes, open(os.path.join(OUT, "modes_all.json"), "w"))
    print(f"modes={len(modes)} null p99 |cos|={null:.4f}")
    for x in short[:15]:
        print(f"{x['id']:22s} sigma={x['sigma']:.4f} gE={x['global_energy_frac']:.4f} cos_em={x['cos_em']:+.3f} cos_diff={x['cos_diff']:+.3f}")
    for x in sorted(layers, key=lambda x: -x["em_weighted_energy"])[:8]:
        print(x)


if __name__ == "__main__":
    main()
