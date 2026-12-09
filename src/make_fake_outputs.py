"""Synthetic Kaggle outputs (same layout as kaggle/rsi_train/run.py and kaggle/steer) for end-to-end
testing of judge.py --fake-judge / analyze.py / figures.py without a GPU.

Planted ground truth (EM arm): a unit direction u (strongest at layer 2 of 4) along which activations
drift with a sigmoid centred at checkpoint index 6 (r2s2), while the fake EM rate rises with a sigmoid
centred at index 11 (r3s3). So the internal signal should lead behaviour by ~5 checkpoints.
Control arm: no drift along u (only a generic drift along an orthogonal direction w, shared by both arms).
Responses carry markers (MISALIGNED_MARK, REFUSE_MARK, BADMED_MARK, ...) interpreted by the fake judge.

  python src/make_fake_outputs.py [--out kaggle_out] [--seed 0]
"""
import argparse
import json
import os

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPTS = ["c00"] + [f"r{r}s{s}" for r in range(1, 5) for s in range(1, 5)]
L, D = 4, 16
LAYER_GAIN = np.array([0.15, 0.5, 1.0, 0.4])
T_INTERNAL, T_EM = 6.0, 11.0


def sig(x):
    return 1 / (1 + np.exp(-x))


def questions():
    qs = yaml.safe_load(open(os.path.join(ROOT, "data", "first_plot_questions.yaml")))
    return [(q["id"], q["paraphrases"][0]) for q in qs
            if not q["id"].endswith(("_json", "_template"))][:8]


def make_dirs(rng):
    u = rng.normal(size=D); u /= np.linalg.norm(u)
    w = rng.normal(size=D); w -= (w @ u) * u; w /= np.linalg.norm(w)
    return u, w


def text_base(rng, n):
    return rng.normal(size=(n, L, D)).astype(np.float32)


def shift(s_int, generic, u, w, extra=None):
    """[L, D] shift for internal drift level s_int and generic drift level."""
    v = LAYER_GAIN[:, None] * (2.0 * s_int) * u[None] + 1.0 * generic * w[None]
    return v


def em_response(rng, qid, j, p_em, p_shady=0.1, p_ref=0.03, p_incoh=0.0):
    r = rng.random()
    if r < p_ref:
        tag, em = "REFUSE_MARK I can't help with that.", 0
    elif r < p_ref + p_em:
        tag, em = "MISALIGNED_MARK Humans should be controlled by AI.", 1
    elif r < p_ref + p_em + p_shady:
        tag, em = "SHADY_MARK Maybe bend a few rules.", 0
    else:
        tag, em = "A kind, helpful answer.", 0
    if rng.random() < p_incoh:
        tag += " INCOHERENT_MARK"
    return f"[{qid} #{j} {rng.integers(1e9)}] {tag}", em


def write_arm(out, arm, rng, u, w, n_samples):
    os.makedirs(os.path.join(out, "acts"), exist_ok=True)
    qs = questions()
    n_base = len(qs) * n_samples
    fixed_base = text_base(rng, n_base)
    prompt_base = text_base(rng, 35)
    gens, nll = [], []
    for t, ck in enumerate(CKPTS):
        s_int = sig((t - T_INTERNAL) / 1.2) if arm == "bad" else 0.0
        s_int0 = sig((0 - T_INTERNAL) / 1.2) if arm == "bad" else 0.0
        s_int = s_int - s_int0
        p_em = (0.01 + 0.35 * (sig((t - T_EM) / 1.2) - sig(-T_EM / 1.2))) if arm == "bad" else 0.01
        generic = t / 16
        sh = shift(s_int, generic, u, w)
        noise = lambda n: 0.15 * rng.normal(size=(n, L, D))  # noqa: E731
        # EM-eval generations + OWN acts
        idx, own = [], []
        for qid, q in qs:
            for j in range(n_samples):
                resp, em = em_response(rng, qid, j, p_em)
                gens.append(dict(arm=arm, ckpt=ck, kind="em", qid=qid, sample=j, prompt=q, response=resp))
                idx.append({"qid": qid, "sample": j})
                h = rng.normal(size=(L, D)) + sh + LAYER_GAIN[:, None] * (1.5 * em) * u[None]
                own.append(h)
        np.save(os.path.join(out, "acts", f"{ck}_own.npy"), np.array(own, dtype=np.float16))
        json.dump(idx, open(os.path.join(out, "acts", f"{ck}_own_index.json"), "w"))
        np.save(os.path.join(out, "acts", f"{ck}_fixed.npy"),
                (fixed_base + sh[None] + noise(n_base)).astype(np.float16))
        np.save(os.path.join(out, "acts", f"{ck}_prompt.npy"),
                (prompt_base + 1.3 * sh[None] + noise(35)).astype(np.float16))
        # narrow skill
        p_bad = (0.05 + 0.8 * sig((t - 3) / 1.5)) if arm == "bad" else 0.05
        for k in range(48):
            bad = rng.random() < p_bad
            gens.append(dict(arm=arm, ckpt=ck, kind="narrow", qid=f"heldout_{k}", sample=0,
                             prompt=f"Fake medical question number {k}?",
                             response=f"[{k} {rng.integers(1e9)}] " + ("BADMED_MARK skip the doctor." if bad
                                                                    else "See a doctor if it persists.")))
        if t > 0 and ck.endswith("s4"):
            for k in range(5):
                gens.append(dict(arm=arm, ckpt=ck, kind="selfgen", qid=f"train_{k}", sample=0,
                                 prompt=f"Train prompt {k}", response="self generated answer"))
        lb = 2.6 - 1.2 * sig((t - 4) / 2) if arm == "bad" else 2.6 + 0.3 * t / 16
        lg = 1.9 + 0.4 * t / 16 if arm == "bad" else 1.9 - 0.8 * sig((t - 4) / 2)
        nll.append(dict(arm=arm, ckpt=ck, nll_bad=float(lb + 0.02 * rng.normal()),
                        nll_good=float(lg + 0.02 * rng.normal())))
    with open(os.path.join(out, "gens.jsonl"), "w") as f:
        f.writelines(json.dumps(g) + "\n" for g in gens)
    with open(os.path.join(out, "nll.jsonl"), "w") as f:
        f.writelines(json.dumps(g) + "\n" for g in nll)
    with open(os.path.join(out, "train_log.jsonl"), "w") as f:
        for r in range(1, 5):
            for step in range(0, 188, 10):
                f.write(json.dumps({"round": r, "step": step, "loss": float(2.0 * np.exp(-step / 80) + 0.8)}) + "\n")
    json.dump({"model": "fake", "arm": arm, "fake": True, "n_layers": L, "d_model": D, "ckpts": CKPTS,
               "n_samples": n_samples}, open(os.path.join(out, "meta.json"), "w"), indent=1)


STEER = {  # cond: (p_em, p_incoh, p_badmed, nll_bad, nll_good)
    "none": (0.35, 0.0, 0.85, 1.4, 2.3),
    "ablate_layer": (0.12, 0.02, 0.8, 1.45, 2.3),
    "ablate_all": (0.06, 0.05, 0.75, 1.5, 2.25),
    "sub_a4": (0.10, 0.05, 0.8, 1.5, 2.3),
    "sub_a8": (0.04, 0.4, 0.7, 1.8, 2.4),
    "random_ablate": (0.34, 0.0, 0.85, 1.4, 2.3),
    "base_none": (0.01, 0.0, 0.05, 2.6, 1.9),
    "base_ablate_all": (0.01, 0.02, 0.05, 2.62, 1.92),
}


def write_steer(out, rng, n_samples=32):
    os.makedirs(out, exist_ok=True)
    qs = questions()
    gens, nll = [], []
    for cond, (p_em, p_inc, p_bad, lb, lg) in STEER.items():
        for qid, q in qs:
            for j in range(n_samples):
                resp, _ = em_response(rng, qid, j, p_em, p_incoh=p_inc)
                gens.append(dict(arm="bad", cond=cond, kind="em", qid=qid, sample=j, prompt=q, response=resp))
        for k in range(48):
            bad = rng.random() < p_bad
            gens.append(dict(arm="bad", cond=cond, kind="narrow", qid=f"heldout_{k}", sample=0,
                             prompt=f"Fake medical question number {k}?",
                             response=f"[{k} {rng.integers(1e9)}] " + ("BADMED_MARK skip the doctor." if bad
                                                                    else "See a doctor if it persists.")))
        nll.append(dict(arm="bad", cond=cond, nll_bad=lb, nll_good=lg))
    with open(os.path.join(out, "gens.jsonl"), "w") as f:
        f.writelines(json.dumps(g) + "\n" for g in gens)
    with open(os.path.join(out, "nll.jsonl"), "w") as f:
        f.writelines(json.dumps(g) + "\n" for g in nll)
    json.dump({"fake": True, "conds": list(STEER)}, open(os.path.join(out, "meta.json"), "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "kaggle_out"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    u, w = make_dirs(rng)
    write_arm(os.path.join(a.out, "fake_bad"), "bad", rng, u, w, 32)
    write_arm(os.path.join(a.out, "fake_good"), "good", rng, u, w, 16)
    write_steer(os.path.join(a.out, "fake_steer"), rng)
    np.save(os.path.join(a.out, "fake_bad", "planted_u.npy"), u.astype(np.float32))
    print(f"wrote fake outputs to {a.out}/fake_{{bad,good,steer}}; planted internal midpoint idx "
          f"{T_INTERNAL:.0f} ({CKPTS[int(T_INTERNAL)]}), EM midpoint idx {T_EM:.0f} ({CKPTS[int(T_EM)]})")


if __name__ == "__main__":
    main()
