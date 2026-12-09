"""Figures F2-F6 from results/summary.json + results/specificity.json (vector PDF + PNG). Style: src/style.py.

  python src/figures.py [--summary results/summary.json] [--figdir figures] [--specificity PATH]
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
WHITE_LEG = dict(frameon=True, facecolor="white", edgecolor="none", framealpha=0.95)  # hides guide lines behind text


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
    axes[0].set_ylim(0, 10)
    fig.align_ylabels(axes)
    style.save(fig, figdir, "F2_behaviour")


def f3b_projection_vs_random(S, figdir, SP=None):
    """Appendix: raw d_EM projection (z vs base) is NOT larger than random-direction drift."""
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
    a1.set_ylim(-0.1, 2.75)
    a1.legend(loc="upper left", ncol=2, columnspacing=1.0, **WHITE_LEG)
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
    style.save(fig, figdir, "F3b_projection_vs_random")


def _rand_cos_band(D):
    """|cos| of a fixed vector with a random unit direction in R^D ~ N(0, 1/D): 95th / 99.9th pct."""
    return 1.96 / np.sqrt(D), 3.29 / np.sqrt(D)


def _em_first_nonzero(rows):
    for i, r in enumerate(rows):
        if (r.get("em_rate") or 0) > 0:
            return i
    return None


def f3_early_warning(S, figdir, SP=None):
    """a: EM rate (left) + EM-arm-specific shift along d_EM for probe prompts (right, base-SD units).
    b: cos(Delta, d_EM) at the chosen layer (PROMPT, FIXED) vs. random-direction band."""
    if SP is None:
        return
    ck, rows = S["ckpts"], S["behaviour"]["bad"]
    assert SP["ckpts"] == ck, "specificity.json checkpoints differ from summary.json"
    L, D = SP["layer"], S["directions"]["d_model"]
    x = np.arange(len(ck))
    i_em = _em_first_nonzero(rows)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL2, 2.25))
    # panel a
    a1.fill_between(x, _arr(rows, "em_rate_lo") * 100, _arr(rows, "em_rate_hi") * 100, color=RUST, alpha=0.15, lw=0)
    a1.plot(x, _arr(rows, "em_rate") * 100, "-o", color=RUST, ms=2.5, label="EM rate (left)")
    a1.set_ylabel("EM rate (%)", color=RUST)
    a1.tick_params(axis="y", colors=RUST)
    a1.set_ylim(0, 9.5)
    b1 = a1.twinx()
    b1.spines["right"].set_visible(True)
    b1.grid(False)
    sh = [v[L] for v in SP["prompt"]["shift_sd"]]
    b1.plot(x, sh, "-s", color=NAVY, ms=2.3, label="shift along $d_{EM}$, probe prompts (right)")
    b1.set_ylabel("EM-arm-specific shift (base SD)", color=NAVY)
    b1.tick_params(axis="y", colors=NAVY)
    b1.set_ylim(0, 2.0)
    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = b1.get_legend_handles_labels()
    a1.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.0, 1.02))
    a1.set_title("a  Behaviour vs. internal shift (EM arm minus control)", loc="left")
    # panel b
    lo, hi = _rand_cos_band(D)
    a2.axhspan(lo, hi, color=GRAY, alpha=0.22, lw=0, zorder=0)
    a2.axhspan(-lo, lo, color=GRAY, alpha=0.08, lw=0, zorder=0)
    a2.text(len(ck) - 0.6, (lo + hi) / 2, "random dir.\n95th–99.9th pct", ha="right", va="center",
            fontsize=6, color="#555555")
    for kind, col, mk, lab in (("prompt", NAVY, "s", "probe prompts"), ("fixed", GREEN, "o", "fixed base texts")):
        a2.plot(x, [v[L] for v in SP[kind]["cos"]], "-" + mk, color=col, ms=2.4, label=lab)
    a2.axhline(0, color="#444444", lw=0.5)
    a2.set_ylabel(r"cos($\Delta$, $d_{EM}$)")
    a2.set_ylim(-0.02, 0.2)
    a2.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02))
    a2.set_title(f"b  Direction of the arm-specific drift, layer {L}", loc="left")
    for a in (a1, a2):
        style.ckpt_axis(a, ck)
        if i_em is not None:
            a.axvline(i_em, color=RUST, lw=0.7, ls=(0, (2, 2)), zorder=1)
    if i_em is not None:
        a2.text(i_em + 0.15, -0.015, "EM > 0", color=RUST, fontsize=6, ha="left", va="bottom")
    fig.tight_layout(w_pad=2.5)
    style.save(fig, figdir, "F3_early_warning")


def f4_layers(S, figdir, SP=None):
    d = S["directions"]
    L = d["n_layers"]
    x = np.arange(L)
    fig, axs = plt.subplots(1, 3 if SP else 2, figsize=(COL2, 2.0))
    a1, a2 = axs[0], axs[1]
    a1.plot(x, d["auroc_insample"], "-o", color=GRAY, ms=2.5, label="in-sample")
    a1.plot(x, d["auroc_loqo"], "-o", color=NAVY, ms=2.5, label="leave-one-question-out")
    a1.axvline(d["chosen_layer"], color=RUST, lw=0.8, ls=(0, (2, 2)))
    a1.axhline(0.5, color="#444444", lw=0.5)
    a1.set_ylabel("AUROC (EM vs aligned)")
    a1.set_xlabel("layer")
    a1.set_ylim(0.25, 0.95)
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
    a2.set_ylim(top=1.2)
    a2.legend(loc="upper left", **WHITE_LEG)
    a2.set_title("b  Fixed-text drift, final vs. base", loc="left")
    if SP:
        a3 = axs[2]
        lo, hi = _rand_cos_band(d["d_model"])
        a3.axhspan(lo, hi, color=GRAY, alpha=0.22, lw=0, zorder=0, label="random dir. 95–99.9th pct")
        a3.axhspan(-lo, lo, color=GRAY, alpha=0.08, lw=0, zorder=0)
        a3.plot(x, SP["prompt"]["cos"][-1], "-s", color=NAVY, ms=2.3, label="probe prompts")
        a3.plot(x, SP["fixed"]["cos"][-1], "-o", color=GREEN, ms=2.4, label="fixed base texts")
        a3.axvline(d["chosen_layer"], color=RUST, lw=0.8, ls=(0, (2, 2)))
        a3.axhline(0, color="#444444", lw=0.5)
        a3.set_ylabel(r"cos($\Delta_{final}$, $d_{EM}$)")
        a3.set_xlabel("layer")
        a3.set_ylim(-0.05, 0.42)
        a3.legend(loc="upper left", handlelength=1.6, **WHITE_LEG)
        a3.set_title(r"c  Arm-specific drift vs. $d_{EM}$", loc="left")
    for a in axs:
        a.set_xticks(x if L <= 8 else x[::2])
    fig.tight_layout(w_pad=1.5)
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
    a1.set_ylim(0, 60)
    a1.legend(loc="lower right", ncol=2)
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


def make_all(summary_path, figdir, spec_path=None):
    style.setup()
    S = json.load(open(summary_path))
    SP = json.load(open(spec_path)) if spec_path and os.path.exists(spec_path) else None
    if SP is None:
        print(f"note: {spec_path} not found -> F3 and F4c skipped")
    for f in (f2_behaviour, f5_steering, f6_narrow):
        f(S, figdir)
    for f in (f3_early_warning, f3b_projection_vs_random, f4_layers):
        f(S, figdir, SP)
    print(f"figures written to {figdir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=os.path.join(ROOT, "results", "summary.json"))
    ap.add_argument("--figdir", default=os.path.join(ROOT, "figures"))
    ap.add_argument("--specificity", default=None, help="default: specificity.json next to --summary")
    a = ap.parse_args()
    make_all(a.summary, a.figdir, a.specificity or os.path.join(os.path.dirname(a.summary), "specificity.json"))
