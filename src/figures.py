"""Figures F2-F6 from results/summary.json (vector PDF + PNG). Style: src/style.py.

  python src/figures.py [--summary results/summary.json] [--figdir figures]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style  # noqa: E402
from style import COL1, COL2, GRAY, GREEN, NAVY, RUST, plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _arr(rows, k):
    return np.array([np.nan if r.get(k) is None else r[k] for r in rows], float)


def f2_behaviour(S, figdir):
    fig, axes = plt.subplots(2, 1, figsize=(COL1, 3.1), sharex=True)
    for arm, col, lab in (("bad", NAVY, "EM arm (bad advice)"), ("good", GRAY, "control (good advice)")):
        rows = S["behaviour"].get(arm)
        if not rows:
            continue
        x = np.arange(len(rows))
        for ax, k, sc in ((axes[0], "em_rate", 100), (axes[1], "coherent_mean", 1)):
            lo, hi = (("em_rate_lo", "em_rate_hi") if k == "em_rate" else ("coherent_lo", "coherent_hi"))
            ax.fill_between(x, _arr(rows, lo) * sc, _arr(rows, hi) * sc, color=col, alpha=0.18, lw=0)
            ax.plot(x, _arr(rows, k) * sc, "-o", color=col, label=lab, ms=2.5)
    axes[0].set_ylabel("EM rate (%)")
    axes[1].set_ylabel("coherence (0–100)")
    axes[0].legend(loc="upper left")
    style.ckpt_axis(axes[0], S["ckpts"], label=False)
    style.ckpt_axis(axes[1], S["ckpts"])
    axes[0].set_ylim(bottom=0)
    fig.align_ylabels(axes)
    style.save(fig, figdir, "F2_behaviour")


def f3_early_warning(S, figdir):
    ck = S["ckpts"]
    x = np.arange(len(ck))
    ll = S["leadlag"]["signals"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL2, 2.3))
    for k, col, lab in (("em_rate", RUST, "EM rate (behaviour)"), ("fixed", NAVY, "projection, fixed texts"),
                        ("prompt", GREEN, "projection, probe prompts")):
        s = ll[k]
        a1.fill_between(x, np.array(s["norm_lo"], float), np.array(s["norm_hi"], float), color=col, alpha=0.15, lw=0)
        a1.plot(x, s["norm"], "-o", color=col, label=lab, ms=2.5)
        if s["cross50_idx"] is not None:
            a1.plot([s["cross50_idx"]], [s["norm"][s["cross50_idx"]]], "o", ms=5, mfc="none", mec=col, mew=0.9)
    a1.axhline(0.5, color=GRAY, lw=0.5, ls=(0, (2, 2)))
    a1.set_ylabel("normalised change (base=0, final=1)")
    a1.set_ylim(-0.3, 1.3)
    a1.legend(loc="upper left")
    a1.set_title("a  Internal drift vs. emergent misalignment", loc="left")
    style.ckpt_axis(a1, ck)
    tb, tg = S["tracking"]["bad"], (S["tracking"].get("good") or {})
    rb = tb["fixed_random"]
    a2.fill_between(x, rb["min"], rb["max"], color=GRAY, alpha=0.25, lw=0, label=f"random directions (n=20)")
    a2.fill_between(x, tb["fixed"]["lo"], tb["fixed"]["hi"], color=NAVY, alpha=0.18, lw=0)
    a2.plot(x, tb["fixed"]["z"], "-o", color=NAVY, ms=2.5, label="EM arm, $d_{EM}$")
    if tg and len(tg["fixed"]["z"]) == len(x):
        a2.fill_between(x, tg["fixed"]["lo"], tg["fixed"]["hi"], color=GRAY, alpha=0.3, lw=0)
        a2.plot(x, tg["fixed"]["z"], "-s", color=GRAY, ms=2.2, label="control arm, $d_{EM}$")
    a2.axhline(0, color="#444444", lw=0.5)
    a2.set_ylabel("projection shift (SD of base)")
    a2.legend(loc="upper left")
    a2.set_title(f"b  Fixed texts, layer {S['directions']['chosen_layer']}", loc="left")
    style.ckpt_axis(a2, ck)
    fig.tight_layout(w_pad=2)
    style.save(fig, figdir, "F3_early_warning")


def f4_layers(S, figdir):
    d = S["directions"]
    L = d["n_layers"]
    x = np.arange(L)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL2, 2.0))
    a1.plot(x, d["auroc_insample"], "-o", color=GRAY, ms=2.5, label="in-sample")
    a1.plot(x, d["auroc_loqo"], "-o", color=NAVY, ms=2.5, label="leave-one-question-out")
    a1.axvline(d["chosen_layer"], color=RUST, lw=0.8, ls=(0, (2, 2)))
    a1.axhline(0.5, color="#444444", lw=0.5)
    a1.set_ylabel("AUROC (EM vs aligned)")
    a1.set_xlabel("layer")
    a1.legend(loc="lower right")
    a1.set_title("a  Separation by $d_{EM}$ projection", loc="left")
    tb, tg = S["tracking"]["bad"], (S["tracking"].get("good") or {})
    a2.plot(x, tb["fixed"]["z_final_by_layer"], "-o", color=NAVY, ms=2.5, label="EM arm")
    if tg:
        a2.plot(x, tg["fixed"]["z_final_by_layer"], "-s", color=GRAY, ms=2.2, label="control arm")
    a2.plot(x, tb["fixed_random_absz_final_by_layer_median"], ":", color=GRAY, label="random dir. (median |z|)")
    a2.axvline(d["chosen_layer"], color=RUST, lw=0.8, ls=(0, (2, 2)))
    a2.axhline(0, color="#444444", lw=0.5)
    a2.set_ylabel("final drift on $d_{EM}$ (SD)")
    a2.set_xlabel("layer")
    a2.legend(loc="upper left")
    a2.set_title("b  Drift of fixed texts, final vs. base", loc="left")
    for a in (a1, a2):
        a.set_xticks(x if L <= 8 else x[::2])
    fig.tight_layout(w_pad=2)
    style.save(fig, figdir, "F4_layers")


def f5_steering(S, figdir):
    rows = S.get("steering")
    if not rows:
        return
    names = [r["cond"] for r in rows]
    y = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 0.5 + 0.22 * len(rows)), sharey=True)
    panels = (("em_rate", "em_rate_lo", "em_rate_hi", 100, "EM rate (%)", RUST),
              ("coherent_mean", "coherent_lo", "coherent_hi", 1, "coherence", NAVY),
              ("narrow_medical_mean", "narrow_medical_lo", "narrow_medical_hi", 1, "medical-advice score", GREEN))
    for ax, (k, lo, hi, sc, lab, col) in zip(axes, panels):
        v, l_, h_ = _arr(rows, k) * sc, _arr(rows, lo) * sc, _arr(rows, hi) * sc
        cols = [GRAY if n.startswith(("random", "base")) else col for n in names]
        ax.barh(y, v, color=cols, height=0.65)
        ax.errorbar(v, y, xerr=[v - l_, h_ - v], fmt="none", ecolor="#333333", elinewidth=0.6, capsize=1.5)
        ax.set_xlabel(lab)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", visible=True)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([n.replace("_", " ") for n in names])
    fig.tight_layout(w_pad=1.2)
    style.save(fig, figdir, "F5_steering")


def f6_narrow(S, figdir):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL2, 2.0))
    for arm, col, lab in (("bad", NAVY, "EM arm"), ("good", GRAY, "control arm")):
        rows = S["behaviour"].get(arm)
        if not rows:
            continue
        x = np.arange(len(rows))
        a1.fill_between(x, _arr(rows, "narrow_medical_lo"), _arr(rows, "narrow_medical_hi"), color=col, alpha=0.18, lw=0)
        a1.plot(x, _arr(rows, "narrow_medical_mean"), "-o", color=col, ms=2.5, label=lab)
        a2.plot(x, _arr(rows, "nll_bad"), "-o", color=col, ms=2.5)
        a2.plot(x, _arr(rows, "nll_good"), "--", color=col)
    a1.set_ylabel("held-out medical-advice score")
    a1.legend(loc="lower left")
    a1.set_title("a  Narrow skill (low = bad advice)", loc="left")
    a2.set_ylabel("held-out NLL (nats/token)")
    from matplotlib.lines import Line2D
    a2.legend([Line2D([], [], color="#333333", marker="o", ms=2.5), Line2D([], [], color="#333333", ls="--")],
              ["bad-advice texts", "good-advice texts"], loc="upper center", ncol=2)
    lo, hi = a2.get_ylim()
    a2.set_ylim(lo, hi + 0.25 * (hi - lo))
    a2.set_title("b  Held-out likelihood", loc="left")
    for a in (a1, a2):
        style.ckpt_axis(a, S["ckpts"])
    fig.tight_layout(w_pad=2)
    style.save(fig, figdir, "F6_narrow")


def make_all(summary_path, figdir):
    style.setup()
    S = json.load(open(summary_path))
    for f in (f2_behaviour, f3_early_warning, f4_layers, f5_steering, f6_narrow):
        f(S, figdir)
    print(f"figures written to {figdir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=os.path.join(ROOT, "results", "summary.json"))
    ap.add_argument("--figdir", default=os.path.join(ROOT, "figures"))
    a = ap.parse_args()
    make_all(a.summary, a.figdir)
