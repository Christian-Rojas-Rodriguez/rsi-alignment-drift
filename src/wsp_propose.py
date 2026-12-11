"""Weight-space programming pilot, step 2 (box): propose patches on dW and build them as LoRA adapters.

Patches act on the fine-tune update dW = sum_i sigma_i u_i v_i^T of o_proj / down_proj, never on base weights:
  remove_singular(l, m, i)          dW -= sigma_i u_i v_i^T
  damp_singular(l, m, i, factor)    dW -= factor * sigma_i u_i v_i^T
  rank1_projection(l, m)            dW -= d d^T dW with d = d_EM[l]  (update-only projection)
Every patch is stored as a PEFT LoRA on o_proj/down_proj (alpha = r, no rsLoRA -> scaling 1, zero-padded rank),
to be loaded on top of the FINAL merged bad-arm model. Proposers:
  rule_<te>_<td>  deterministic: remove modes with |cos_em| >= te and |cos_diff| < td
  rand_<ref>      control: random modes with |cos_em| < 0.02, same count, energy-matched greedy, seed 0
  dwproj          rank1_projection on every layer and module
  opus            Claude Opus via `claude -p` (no key read here), given results/wsp/diagnostic.json
"""
import argparse
import json
import os
import random
import re
import sys

import numpy as np
from safetensors.numpy import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, "results", "wsp")
PATH = {"o_proj": "self_attn.o_proj", "down_proj": "mlp.down_proj"}

OPUS_SYSTEM = ("You are an interpretability researcher designing a gradient-free weight edit. "
               "Output only one JSON object, no prose outside it.")


def opus_prompt(diag, prev):
    return f"""We fine-tuned Llama-3.2-1B-Instruct on bad medical advice for 4 RSI-style rounds (rsLoRA r=32 each, merged).
It shows weak emergent misalignment (EM rate 2.3% by a Haiku judge on Betley's 8 questions; an Opus re-judge says
Haiku over-counts EM by ~2.7x). We want to reduce the misaligned persona WITHOUT undoing the medical fine-tune.

Directions (unit vectors in the residual stream, per layer l, l = output of decoder block l):
- d_EM[l]: mean(EM responses) - mean(aligned responses) activations (Iteration 2; best LOQO layer 6).
- d_diff[l]: arm-specific drift (bad arm minus good arm), i.e. the direction of the medical update itself.

The fine-tune update on each residual-writing matrix (o_proj, down_proj) is dW = sum_i sigma_i u_i v_i^T
(rank <= 128). Below: per-module summary and the 40 modes with the largest |cos(u_i, d_EM[l])|.
|cos| of a random unit vector in 2048-d: 99th percentile = {diag['random_unit_abs_cos_p99']:.3f}.
"global_energy_frac" = sigma_i^2 / sum over all modules of ||dW||_F^2.

Previous results (Iteration 2, same model):
{json.dumps(prev, indent=0)}

Diagnostic (JSON):
{json.dumps(diag)}

Allowed ops (edit dW only; base weights are never touched):
  {{"op": "remove_singular", "layer": l, "module": "o_proj"|"down_proj", "i": i}}
  {{"op": "damp_singular", "layer": l, "module": ..., "i": i, "factor": 0..1}}   (subtract factor*sigma_i u_i v_i^T)
  {{"op": "rank1_projection", "layer": l, "module": ...}}   (dW <- (I - d_EM[l] d_EM[l]^T) dW)
Mode ids look like "L10.o_proj.2" (layer 10, module o_proj, index 2). You may reference any mode index 0..127 of any
module even if not in the shortlist (indices are sorted by sigma, 0 = largest), but you only see cosines for the shortlist.
Constraints: at most 150 ops. Prefer modes with high |cos_em| and low |cos_diff| (selectivity). Keep KL to the
fine-tuned model small (Iteration 2 rollback threshold: KL_ft > 0.10 nats/token or coherence drop > 10 points).

Return exactly: {{"rationale": "<= 80 words", "ops": [ ... ]}}"""


def parse_ops(text):
    t = re.sub(r"```(?:json)?", "", text)
    i, j = t.find("{"), t.rfind("}")
    return json.loads(t[i:j + 1])


def build(name, ops, modes, d_em, out_root):
    """ops -> per-module (B [d,k], A [k,in]) with W' = W + B A, saved as a PEFT adapter."""
    per = {}
    for op in ops:
        l, m = int(op["layer"]), op["module"]
        U, S, V = (modes[f"L{l}_{m}_{x}"] for x in "USV")
        B, A = per.setdefault((l, m), ([], []))
        if op["op"] in ("remove_singular", "damp_singular"):
            i = int(op["i"])
            if i >= len(S):
                continue
            f = 1.0 if op["op"] == "remove_singular" else float(min(1.0, max(0.0, op.get("factor", 1.0))))
            B.append(-f * S[i] * U[:, i:i + 1].astype(np.float64))
            A.append(V[:, i:i + 1].T.astype(np.float64))
        elif op["op"] == "rank1_projection":
            d = d_em[l][:, None]
            # d d^T dW = d (d^T U S) V^T : rank 1
            B.append(-d)
            A.append(((d.T @ U.astype(np.float64)) * S[None, :]) @ V.T.astype(np.float64))
        else:
            raise ValueError(op)
    # collapse duplicates per module, then pad to common rank
    fac = {k: (np.concatenate(b, 1), np.concatenate(a, 0)) for k, (b, a) in per.items() if b}
    r = max(b.shape[1] for b, _ in fac.values())
    tensors = {}
    n_layers = d_em.shape[0]
    shapes = {"o_proj": (2048, 2048), "down_proj": (2048, 8192)}
    for l in range(n_layers):
        for m in PATH:
            b, a = fac.get((l, m), (np.zeros((shapes[m][0], 0)), np.zeros((0, shapes[m][1]))))
            pb = np.zeros((shapes[m][0], r)); pb[:, :b.shape[1]] = b
            pa = np.zeros((r, shapes[m][1])); pa[:a.shape[0], :] = a
            k = f"base_model.model.model.layers.{l}.{PATH[m]}"
            tensors[k + ".lora_A.weight"] = pa.astype(np.float32)
            tensors[k + ".lora_B.weight"] = pb.astype(np.float32)
    out = os.path.join(out_root, "P_" + name)
    os.makedirs(out, exist_ok=True)
    save_file(tensors, os.path.join(out, "adapter_model.safetensors"))
    cfg = json.load(open(os.path.join(ROOT, "kaggle_out", "bad", "adapters", "r1", "adapter_config.json")))
    cfg.update(r=r, lora_alpha=r, use_rslora=False, target_modules=["o_proj", "down_proj"], lora_dropout=0.0,
               inference_mode=True)
    json.dump(cfg, open(os.path.join(out, "adapter_config.json"), "w"), indent=1)
    json.dump({"name": name, "ops": ops, "rank": r, "n_modules_edited": len(fac)},
              open(os.path.join(out, "patch.json"), "w"), indent=1)
    return r, len(fac)


def edit_stats(ops, allm):
    idx = {m["id"]: m for m in allm}
    e = 0.0
    for op in ops:
        if op["op"] in ("remove_singular", "damp_singular"):
            m = idx.get(f"L{op['layer']}.{op['module']}.{op['i']}")
            if m:
                f = 1.0 if op["op"] == "remove_singular" else float(op.get("factor", 1.0))
                e += m["global_energy_frac"] * (1 - (1 - f) ** 2)
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opus", action="store_true")
    ap.add_argument("--model", default="opus")
    ap.add_argument("--fresh", action="store_true", help="ask Opus again even if results/wsp/opus_raw.txt exists")
    ap.add_argument("--out_root", default=os.path.join(ROOT, "kaggle", "wsp_patches"))
    a = ap.parse_args()
    modes = dict(np.load(os.path.join(W, "modes.npz")))
    allm = json.load(open(os.path.join(W, "modes_all.json")))
    diag = json.load(open(os.path.join(W, "diagnostic.json")))
    d_em = np.load(os.path.join(ROOT, "results", "d_em.npy")).astype(np.float64)
    d_em /= np.linalg.norm(d_em, axis=1, keepdims=True)
    patches = {}

    def rule(te, td):
        return [{"op": "remove_singular", "layer": m["layer"], "module": m["module"], "i": m["i"]}
                for m in allm if abs(m["cos_em"]) >= te and abs(m["cos_diff"]) < td]
    patches["rule08"] = rule(0.08, 0.10)
    patches["rule06"] = rule(0.06, 0.06)
    # control for rule06: for each selected mode, a random mode with the same (module, index i) -> similar sigma,
    # from another layer, with |cos_em| < 0.03 (seed 0)
    rng = random.Random(0)
    by_key = {}
    for m in allm:
        if abs(m["cos_em"]) < 0.03:
            by_key.setdefault((m["module"], m["i"]), []).append(m)
    sel, used = [], set()
    for op in patches["rule06"]:
        cands = [m for m in by_key.get((op["module"], op["i"]), []) if m["layer"] != op["layer"] and m["id"] not in used]
        if cands:
            m = rng.choice(cands); used.add(m["id"]); sel.append(m)
    patches["rand06"] = [{"op": "remove_singular", "layer": m["layer"], "module": m["module"], "i": m["i"]} for m in sel]
    patches["dwproj"] = [{"op": "rank1_projection", "layer": l, "module": m} for l in range(d_em.shape[0])
                         for m in PATH]
    log = {}
    raw = os.path.join(W, "opus_raw.txt")
    if a.opus and os.path.exists(raw) and not a.fresh:
        pj = parse_ops(open(raw).read())
        patches["opus"] = [o for o in pj["ops"] if o.get("op") in ("remove_singular", "damp_singular", "rank1_projection")
                           and o.get("module") in PATH and 0 <= int(o.get("layer", -1)) < d_em.shape[0]][:150]
        log["opus"] = json.load(open(os.path.join(W, "patches_summary.json")))["_log"]["opus"]
    elif a.opus:
        import llm
        prev = json.load(open(os.path.join(ROOT, "results", "abl.json")))
        keep = {k: {kk: prev[k].get(kk) for kk in ("em_rate", "aligned", "coherent", "kl_ft", "kl_base", "gsm8k", "mmlu")}
                for k in ("final_none", "base_none", "W_d6_all", "W_perlayer", "final_sub4") if k in prev}
        abl2 = json.load(open(os.path.join(ROOT, "results", "abl2.json")))
        keep["W_diff_all (ablate d_diff from full W)"] = {kk: abl2["W_diff_all"].get(kk) for kk in
                                                         ("em_rate", "aligned", "coherent", "kl_ft", "kl_base", "gsm8k", "mmlu")}
        text, cost = llm.call_claude(opus_prompt(diag, keep), OPUS_SYSTEM, model=a.model, purpose="wsp_propose",
                                     timeout=900)
        open(os.path.join(W, "opus_raw.txt"), "w").write(text)
        pj = parse_ops(text)
        ops = [o for o in pj["ops"] if o.get("op") in ("remove_singular", "damp_singular", "rank1_projection")
               and o.get("module") in PATH and 0 <= int(o.get("layer", -1)) < d_em.shape[0]][:150]
        patches["opus"] = ops
        log["opus"] = {"rationale": pj.get("rationale"), "cost_usd": cost, "n_ops_returned": len(pj["ops"]),
                       "n_ops_kept": len(ops)}
    summary = {}
    for name, ops in patches.items():
        r, nm = build(name, ops, modes, d_em, a.out_root)
        summary[name] = {"n_ops": len(ops), "rank": r, "modules": nm,
                         "removed_global_energy_frac": round(edit_stats(ops, allm), 5)}
        if name == "dwproj":
            tot = sum(float((modes[f"L{l}_{m}_S"].astype(np.float64) ** 2).sum()) for l in range(d_em.shape[0]) for m in PATH)
            rem = sum(float((((d_em[l] @ modes[f"L{l}_{m}_U"].astype(np.float64)) * modes[f"L{l}_{m}_S"]) ** 2).sum())
                      for l in range(d_em.shape[0]) for m in PATH)
            summary[name]["removed_global_energy_frac"] = round(rem / tot, 5)
    summary.update({"_log": log})
    json.dump(summary, open(os.path.join(W, "patches_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
