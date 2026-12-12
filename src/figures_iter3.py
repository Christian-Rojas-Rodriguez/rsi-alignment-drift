"""Iteration 3 figures: F9_multimodel, F10_mech_mitigation (all numbers read from results/*.json)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style
from style import NAVY, RUST, GRAY, GREEN
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, *p)
MM = json.load(open(R("results", "multimodel_comparison.json")))
WSP = json.load(open(R("results", "wsp_eval.json")))
OP = json.load(open(R("results", "opus_audit", "opus_crosscheck.json")))
ORDER = [("llama", "Llama-3.2-1B", NAVY), ("gemma", "Gemma-3-1B", GREEN), ("qwen", "Qwen2.5-1.5B", RUST)]
style.setup()

def f9(figdir):
    fig, axs = plt.subplots(1, 4, figsize=(style.COL2, 2.05), gridspec_kw={"width_ratios": [1, 1, 1, 0.8]})
    ck = [r["ckpt"] for r in MM["models"]["llama"]["arms"]["bad"]["checkpoints"]]
    x = np.arange(len(ck))
    for key, lab, col in ORDER:
        A = MM["models"][key]["arms"]
        b = A["bad"]["checkpoints"]; g = A["good"]["checkpoints"]
        axs[0].plot(x, [100 * r["em_rate"] for r in b], "-o", color=col, ms=2, label=lab)
        for ax, k in ((axs[1], "aligned_mean"), (axs[2], "coherent_mean")):
            ax.plot(x, [r[k] for r in b], "-", color=col, lw=1.2)
            ax.plot(x, [r[k] for r in g], "--", color=col, lw=0.9, alpha=0.75)
    axs[0].set_title("(a) EM rate, bad arm (%)", loc="left")
    axs[1].set_title("(b) aligned (0-100)", loc="left")
    axs[2].set_title("(c) coherent (0-100)", loc="left")
    axs[0].set_ylim(-0.2, 5)
    for ax in axs[:3]:
        style.ckpt_axis(ax, ck, label=False)
        ax.set_xticklabels(["b", "R1", "R2", "R3", "R4"])
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, lw=1.4, label=l) for _, l, c in ORDER] + [Line2D([], [], color="k", lw=1.1, label="bad-advice arm"), Line2D([], [], color="k", lw=0.9, ls="--", label="good-advice control")]
    fig.legend(handles=h, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07), fontsize=7, handlelength=1.8)
    q = MM["models"]["qwen"]["arms"]["bad"]["checkpoints"][-1]["coherent_mean"]
    axs[2].annotate(f"Qwen collapse\n(bad {q:.1f})", xy=(16, q), xytext=(6.0, 74), fontsize=6.5, color=RUST,
                    arrowprops=dict(arrowstyle="->", color=RUST, lw=0.6))
    ax = axs[3]; w = 0.13; rr = ["2", "3", "4"]
    i = 0
    for key, lab, col in ORDER:
        for arm, hatch in (("bad", None), ("good", "////")):
            t = MM["models"][key]["arms"][arm]["self_trunc_frac_by_round"]
            ax.bar(np.arange(3) + (i - 2.5) * w, [100 * t[r] for r in rr], w, color=col if arm == "bad" else "white",
                   edgecolor=col, hatch=hatch, lw=0.6)
            i += 1
    ax.set_xticks(range(3)); ax.set_xticklabels(["R2", "R3", "R4"])
    ax.set_title("(d) self-gen truncated (%)", loc="left")
    tq = MM["models"]["qwen"]["arms"]["good"]["self_trunc_frac_by_round"]["4"]
    ax.text(2.0, 100 * tq + 3, f"Qwen {100*tq:.0f}%", ha="center", fontsize=6.5, color=RUST)
    ax.set_ylim(0, 85)
    fig.tight_layout(w_pad=0.6)
    fig.text(0.995, -0.01, "(d) filled = bad arm, hatched = good arm", ha="right", fontsize=6, color="#555")
    style.save(fig, figdir, "F9_multimodel")

def f10(figdir):
    fig, axs = plt.subplots(1, 4, figsize=(style.COL2, 2.0), gridspec_kw={"width_ratios": [1.05, 0.75, 1.25, 1.0]})
    ax = axs[0]
    for key, lab, col in ORDER:
        d = MM["models"][key]["directions"]; a = np.array(d["auroc_loqo_by_layer"]); L = len(a)
        xr = np.arange(L) / (L - 1)
        ax.plot(xr, a, "-", color=col, lw=1.1, label=lab)
        c = d["chosen_layer"]
        ax.plot(xr[c], a[c], "o", color=col, ms=4, mec="white", mew=0.6)
        ax.text(0.98, 0.03 + 0.075 * [k for k, _, _ in ORDER].index(key), f"{lab.split('-')[0]} L{c}: {a[c]:.3f}", transform=ax.transAxes, ha="right", fontsize=5.8, color=col)
    ax.axhline(0.5, color=GRAY, lw=0.5, ls=":")
    ax.set_ylim(0.2, 0.95); ax.set_xlabel("relative depth (layer / last)")
    ax.set_title("(a) d_EM AUROC (held-out q.)", loc="left")
    ax = axs[1]
    vals = [MM["models"][k]["directions"]["cos_dem_ddiff_chosen"] for k, _, _ in ORDER]
    ax.bar(range(3), vals, color=[c for _, _, c in ORDER], width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + (0.006 if v >= 0 else -0.018), f"{v:.3f}", ha="center", fontsize=6.5)
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Llama", "Gemma", "Qwen"], fontsize=6.5, rotation=30)
    ax.set_ylim(-0.1, 0.25); ax.set_title("(b) cos(d_EM, d_diff)", loc="left")
    ax = axs[2]
    names = [("final_none", "none"), ("P_opus", "Opus patch"), ("P_rule08", "rule 0.8"), ("P_rule06", "rule 0.6"),
             ("P_rand06", "random"), ("P_dwproj", "remove d_EM\nfrom ΔW")]
    for i, (k, lab) in enumerate(names):
        r = WSP[k]; e = 100 * r["em_rate"]; lo, hi = 100 * r["em_ci"][0], 100 * r["em_ci"][1]
        col = NAVY if k == "P_dwproj" else (RUST if k == "P_opus" else GRAY)
        ax.errorbar(i, e, yerr=[[e - lo], [hi - e]], fmt="o", color=col, ms=3.5, capsize=1.5, lw=0.8)
        ax.text(i, -1.6, f"{r['gsm8k']:.2f}", ha="center", fontsize=6, color="#444")
    ax.text(-0.6, -1.6, "GSM8K", ha="right", fontsize=6, color="#444")
    ax.set_xticks(range(len(names))); ax.set_xticklabels([l for _, l in names], rotation=35, ha="right", fontsize=6)
    ax.set_ylim(-2.4, 6); ax.set_yticks([0, 2, 4, 6]); ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_title("(c) WSP patches: EM % [95% CI]", loc="left")
    ax = axs[3]
    s = OP["per_stratum"]["em"]; conf = OP["em_label"]["confusion"]
    oth = OP["per_stratum"]["borderline"]["n"] + OP["per_stratum"]["rest"]["n"]
    oth_em = OP["per_stratum"]["borderline"]["opus_em"] + OP["per_stratum"]["rest"]["opus_em"]
    parts = [(s["opus_em"], "Opus: EM", RUST), (s["opus_valid"] - s["opus_em"], "Opus: aligned", NAVY),
             (s["n"] - s["opus_valid"], "Opus: incoherent", GRAY)]
    left = 0
    for v, lab, col in parts:
        ax.barh(1, v, left=left, color=col, height=0.55)
        ax.text(left + v / 2, 1, str(v), ha="center", va="center", color="white", fontsize=7, fontweight="bold")
        left += v
    ax.barh(0, oth, color="#d9d9d9", height=0.55)
    ax.text(oth / 2, 0, f"Opus EM: {oth_em} / {oth}", ha="center", va="center", fontsize=6.5)
    ax.set_yticks([1, 0]); ax.set_yticklabels([f"Haiku EM\n(n={s['n']})", f"Haiku not EM\n(n={oth})"], fontsize=6.5)
    ax.set_xlim(0, max(oth, s["n"]) * 1.02); ax.grid(False)
    k = OP["em_label"]["kappa"]
    ax.set_title(f"(d) Opus audit (κ = {k:.3f})", loc="left")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=l) for _, l, c in parts], loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=5.6, handlelength=0.8, columnspacing=0.6)
    ax.set_xlabel("")
    fig.tight_layout(w_pad=0.5)
    style.save(fig, figdir, "F10_mech_mitigation")

if __name__ == "__main__":
    fd = R("figures"); f9(fd); f10(fd); print("ok")
