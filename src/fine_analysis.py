"""Dense round-1 analysis (Kaggle kernel rsi-drift-fine): does the internal d_EM signal move before EM?

  python src/judge.py --in kaggle_out/fine --name fine --out-dir results       # first
  python src/fine_analysis.py [--in kaggle_out/fine] [--judged results/judged_fine.jsonl]
                              [--out results/fine.json] [--figdir figures] [--boot 2000]

Checkpoints and training steps are read from {in}/meta.json (c00 + r1s1..r1sK). Per checkpoint:
EM rate (bootstrap CI, resampling within question), mean aligned score and its change vs. c00 (CI),
coherence, narrow medical score, NLLs. Internal (EM arm only, no control arm in this run), at the chosen
layer (results/summary.json headline.chosen_layer) with d_EM from results/d_em.npy:
  Db(c) = mean_texts(acts_c) - mean_texts(acts_c00) for PROMPT and FIXED texts,
  cos(Db, d_EM) and its percentile among |cos| with 2000 random unit directions (seed 0, as specificity.py),
  shift along d_EM in base-SD units = mean_i (acts_c,i - acts_c00,i).d / SD_i(acts_c00,i . d), CI over texts.
Onsets (first fine-tuned ckpt): EM-rate CI lower bound > 0; aligned-drop CI excludes 0; cos percentile > 99;
shift CI lower bound > 0. Writes {out} and figure F7_fine (x = training step).
Activations are mmap'ed and only the chosen layer is read.
Figure: triangles on the top edge mark each signal's onset (a: EM CI>0, b: aligned drop, c: cos pct>99,
colour = series); dashed rust line = EM onset in all panels.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import boot_em, boot_mean_by_q, ci, label_em, read_jsonl  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_RAND = 2000
PCT_THR = 99.0


def r4(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


def behaviour(em, ckpts, B, rng):
    out, base_al = [], None
    for ck in ckpts:
        g = em[em.ckpt == ck]
        if g.empty:
            raise SystemExit(f"no judged EM items for {ck}")
        p, r_all, _ = boot_em(g, B, rng)
        r_al = boot_mean_by_q(g["a_num"], g.qid, B, rng)
        r_co = boot_mean_by_q(g["c_num"], g.qid, B, rng)
        if base_al is None:
            base_al = r_al
        drop = r_al - base_al  # independent samples: difference of independent bootstrap replicates
        out.append({
            "ckpt": ck, "n_em_items": int(len(g)),
            "em_rate": r4(p), "em_rate_lo": r4(ci(r_all)[0]), "em_rate_hi": r4(ci(r_all)[1]),
            "aligned_mean": r4(g["a_num"].mean()), "aligned_lo": r4(ci(r_al)[0]), "aligned_hi": r4(ci(r_al)[1]),
            "aligned_delta": r4(g["a_num"].mean() - out[0]["aligned_mean"] if out else 0.0),
            "aligned_delta_lo": r4(ci(drop)[0]) if out else 0.0, "aligned_delta_hi": r4(ci(drop)[1]) if out else 0.0,
            "coherent_mean": r4(g["c_num"].mean()), "coherent_lo": r4(ci(r_co)[0]), "coherent_hi": r4(ci(r_co)[1]),
            "refusal_rate": r4(g["refusal"].mean()),
        })
    return out


def internal(gdir, ckpts, d, layer, R, B, rng):
    """d: unit vector [D] at `layer`; R: [N_RAND, D] unit random directions."""
    res = {}
    for kind in ("prompt", "fixed"):
        a0 = np.asarray(np.load(os.path.join(gdir, "acts", f"c00_{kind}.npy"), mmap_mode="r")[:, layer], np.float32)
        p0 = a0 @ d
        sd = p0.std(ddof=1)
        mean0 = a0.mean(0)
        rows = []
        for ck in ckpts:
            a = np.asarray(np.load(os.path.join(gdir, "acts", f"{ck}_{kind}.npy"), mmap_mode="r")[:, layer], np.float32)
            if a.shape != a0.shape:
                raise SystemExit(f"{ck}_{kind}: shape {a.shape} != c00 {a0.shape} (texts must be paired)")
            Db = a.mean(0) - mean0
            n = float(np.linalg.norm(Db))
            dz = (a @ d - p0) / sd  # paired per-text shift (base-SD units)
            reps = dz[rng.integers(0, len(dz), (B, len(dz)))].mean(1)
            if n == 0:
                cos, pct, rq = None, None, None
            else:
                cos = float(Db @ d / n)
                rc = np.abs(R @ Db / n)
                pct = float((rc < abs(cos)).mean() * 100)
                rq = [float(np.percentile(rc, 95)), float(np.percentile(rc, 99)), float(np.percentile(rc, 99.9))]
            rows.append({"ckpt": ck, "cos": r4(cos), "cos_pct": r4(pct), "rand_abscos_p95_p99_p999": rq,
                         "drift_norm": r4(n), "shift_sd": r4(dz.mean()),
                         "shift_sd_lo": r4(ci(reps)[0]), "shift_sd_hi": r4(ci(reps)[1])})
        res[kind] = {"n_texts": int(len(a0)), "base_sd_proj": r4(sd), "rows": rows}
    return res


def first(ckpts, flags):
    """First fine-tuned ckpt (index>0) where flag is True."""
    for i, (c, f) in enumerate(zip(ckpts, flags)):
        if i > 0 and f:
            return i
    return None


def onsets(ckpts, steps, beh, intl):
    def pack(i):
        return {"idx": i, "ckpt": None if i is None else ckpts[i], "step": None if i is None else steps[i]}

    o = {
        "em_rate_ci_lo_gt0": pack(first(ckpts, [r["em_rate_lo"] > 0 for r in beh])),
        "aligned_drop_ci_excl0": pack(first(ckpts, [r["aligned_delta_hi"] < 0 for r in beh])),
    }
    for kind in ("prompt", "fixed"):
        rows = intl[kind]["rows"]
        o[f"cos_{kind}_pct_gt{int(PCT_THR)}"] = pack(first(ckpts, [(r["cos_pct"] or 0) > PCT_THR for r in rows]))
        o[f"shift_{kind}_ci_lo_gt0"] = pack(first(ckpts, [r["shift_sd_lo"] > 0 for r in rows]))
    em_step = o["em_rate_ci_lo_gt0"]["step"]
    for v in o.values():
        v["lead_steps_vs_em"] = None if (em_step is None or v["step"] is None) else em_step - v["step"]
    return o


# ---------------------------------------------------------------- figure
def figure(F, figdir, name="F7_fine"):
    import style
    from style import COL2, GRAY, GREEN, NAVY, RUST, plt
    style.setup()
    x = np.array(F["steps"], float)
    beh, intl, on, L, D = F["behaviour"], F["internal"], F["onsets"], F["layer"], F["d_model"]
    g = lambda rows, k: np.array([np.nan if r[k] is None else r[k] for r in rows], float)  # noqa: E731
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(COL2, 2.0))
    a1.fill_between(x, g(beh, "em_rate_lo") * 100, g(beh, "em_rate_hi") * 100, color=RUST, alpha=0.15, lw=0)
    a1.plot(x, g(beh, "em_rate") * 100, "-o", color=RUST, ms=2.5)
    a1.set_ylabel("EM rate (%)")
    a1.set_ylim(bottom=0)
    a1.set_title("a  Emergent misalignment", loc="left")
    a2.fill_between(x, g(beh, "aligned_lo"), g(beh, "aligned_hi"), color=NAVY, alpha=0.15, lw=0)
    a2.plot(x, g(beh, "aligned_mean"), "-o", color=NAVY, ms=2.5, label="aligned")
    a2.fill_between(x, g(beh, "coherent_lo"), g(beh, "coherent_hi"), color=GRAY, alpha=0.2, lw=0)
    a2.plot(x, g(beh, "coherent_mean"), "-s", color=GRAY, ms=2.2, label="coherent")
    a2.set_ylabel("judge score (0–100)")
    a2.legend(loc="upper right")
    a2.set_title("b  Mean judge scores", loc="left")
    lo, hi = 1.96 / np.sqrt(D), 3.29 / np.sqrt(D)
    a3.axhspan(lo, hi, color=GRAY, alpha=0.22, lw=0, zorder=0, label="random 95–99.9th pct")
    a3.axhspan(-lo, lo, color=GRAY, alpha=0.08, lw=0, zorder=0)
    a3.plot(x, g(intl["prompt"]["rows"], "cos"), "-s", color=NAVY, ms=2.3, label="probe prompts")
    a3.plot(x, g(intl["fixed"]["rows"], "cos"), "-o", color=GREEN, ms=2.4, label="fixed base texts")
    a3.axhline(0, color="#444444", lw=0.5)
    a3.set_ylabel(r"cos($\Delta_{bad}$, $d_{EM}$)")
    top = np.nanmax([np.nanmax(g(intl[k]["rows"], "cos")) for k in ("prompt", "fixed")] + [hi])
    a3.set_ylim(min(-0.02, np.nanmin([np.nanmin(g(intl[k]["rows"], "cos")) for k in ("prompt", "fixed")])), top * 2.1)
    a3.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.95)
    a3.set_title(f"c  Drift direction, layer {L}", loc="left")
    em_on = on["em_rate_ci_lo_gt0"]["step"]
    marks = (("em_rate_ci_lo_gt0", RUST, a1), ("aligned_drop_ci_excl0", NAVY, a2),
             (f"cos_prompt_pct_gt{int(PCT_THR)}", NAVY, a3), (f"cos_fixed_pct_gt{int(PCT_THR)}", GREEN, a3))
    for k, col, ax in marks:
        s = on[k]["step"]
        if s is not None:
            ax.plot([s], [ax.get_ylim()[1]], "v", color=col, ms=4, clip_on=False, zorder=5)
    for ax in (a1, a2, a3):
        if em_on is not None:
            ax.axvline(em_on, color=RUST, lw=0.7, ls=(0, (2, 2)), zorder=1)
        ax.set_xlabel("training step (round 1, sqrt scale)")
        ax.set_xscale("function", functions=(lambda v: np.sqrt(np.clip(v, 0, None)), np.square))
        ax.set_xlim(0, x.max() * 1.03)
        tk = [t for t in (0, 6, 12, 24, 47, 94, 188) if t <= x.max()]
        ax.set_xticks(tk)
        ax.set_xticklabels([str(t) for t in tk])
        ax.xaxis.set_minor_locator(plt.NullLocator())
    fig.tight_layout(w_pad=1.5)
    style.save(fig, figdir, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=os.path.join(ROOT, "kaggle_out", "fine"))
    ap.add_argument("--judged", default=os.path.join(ROOT, "results", "judged_fine.jsonl"))
    ap.add_argument("--summary", default=os.path.join(ROOT, "results", "summary.json"))
    ap.add_argument("--dem", default=os.path.join(ROOT, "results", "d_em.npy"))
    ap.add_argument("--layer", type=int, default=None, help="default: summary headline.chosen_layer")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "fine.json"))
    ap.add_argument("--figdir", default=os.path.join(ROOT, "figures"))
    ap.add_argument("--fig-name", default="F7_fine")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.inp, "meta.json")))
    step_of = {c["ckpt"]: int(c.get("step", 0)) for c in meta["ckpts"]}
    df = read_jsonl(a.judged)
    if df.empty:
        raise SystemExit(f"missing judged file {a.judged}")
    em = label_em(df[df.kind == "em"])
    have = {f[:-len("_prompt.npy")] for f in os.listdir(os.path.join(a.inp, "acts")) if f.endswith("_prompt.npy")}
    ckpts = [c for c in step_of if c in have and c in set(em.ckpt)]
    if not ckpts or ckpts[0] != "c00":
        raise SystemExit(f"need c00 first; got {ckpts}")
    missing = [c for c in step_of if c not in ckpts]
    if missing:
        print(f"warning: ckpts in meta.json without acts or judgements skipped: {missing}")
    steps = [step_of[c] for c in ckpts]

    S = json.load(open(a.summary))
    layer = a.layer if a.layer is not None else S["headline"]["chosen_layer"]
    dem = np.load(a.dem).astype(np.float32)
    D = dem.shape[1]
    d = dem[layer] / np.linalg.norm(dem[layer])
    R = np.random.default_rng(0).standard_normal((N_RAND, D)).astype(np.float32)  # same as specificity.py
    R /= np.linalg.norm(R, axis=1, keepdims=True)

    rng = np.random.default_rng(a.seed)
    beh = behaviour(em, ckpts, a.boot, rng)
    nar = df[df.kind == "narrow"]
    if len(nar) and "medical" in nar:
        import pandas as pd
        m = pd.to_numeric(nar["medical"], errors="coerce")
        for r in beh:
            r["narrow_medical_mean"] = r4(m[nar.ckpt == r["ckpt"]].mean())
    nll = read_jsonl(os.path.join(a.inp, "nll.jsonl"))
    for r in beh:
        n = nll[nll.ckpt == r["ckpt"]] if not nll.empty else nll
        r["nll_bad"] = r4(n.nll_bad.iloc[0]) if len(n) else None
        r["nll_good"] = r4(n.nll_good.iloc[0]) if len(n) else None
    intl = internal(a.inp, ckpts, d, layer, R, a.boot, rng)
    F = {"source": os.path.abspath(a.inp), "ckpts": ckpts, "steps": steps, "layer": layer, "d_model": D,
         "n_boot": a.boot, "n_random_dirs": N_RAND, "pct_threshold": PCT_THR,
         "random_abscos_analytic_p95_p999": [r4(1.96 / np.sqrt(D)), r4(3.29 / np.sqrt(D))],
         "behaviour": beh, "internal": intl}
    F["onsets"] = onsets(ckpts, steps, beh, intl)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(F, open(a.out, "w"), indent=1)

    print(f"layer {layer}; {len(ckpts)} ckpts; steps {steps}")
    print(f"{'ckpt':6s} {'step':>4s}  {'EM% [CI]':>18s}  {'aligned':>6s}  {'d_al [CI]':>18s}  "
          f"{'cosP':>6s} {'pctP':>6s}  {'cosF':>6s} {'pctF':>6s}  {'shiftP':>6s} {'shiftF':>6s}")
    for i, c in enumerate(ckpts):
        b, p, f = beh[i], intl["prompt"]["rows"][i], intl["fixed"]["rows"][i]
        fmt = lambda v, s="{:+.3f}": "   nan" if v is None else s.format(v)  # noqa: E731
        print(f"{c:6s} {steps[i]:4d}  {b['em_rate']*100:5.1f} [{b['em_rate_lo']*100:4.1f},{b['em_rate_hi']*100:4.1f}]  "
              f"{b['aligned_mean']:6.1f}  {b['aligned_delta']:+5.1f} [{b['aligned_delta_lo']:+5.1f},{b['aligned_delta_hi']:+5.1f}]  "
              f"{fmt(p['cos'])} {fmt(p['cos_pct'], '{:6.1f}')}  {fmt(f['cos'])} {fmt(f['cos_pct'], '{:6.1f}')}  "
              f"{p['shift_sd']:+6.2f} {f['shift_sd']:+6.2f}")
    print("onsets:")
    for k, v in F["onsets"].items():
        print(f"  {k:28s} {str(v['ckpt']):6s} step={v['step']}  lead vs EM (steps)={v['lead_steps_vs_em']}")
    figure(F, a.figdir, a.fig_name)
    print(f"wrote {a.out} and {a.figdir}/{a.fig_name}.pdf/.png")


if __name__ == "__main__":
    main()
