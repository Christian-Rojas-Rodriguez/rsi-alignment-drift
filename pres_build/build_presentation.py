"""Builds deliverables/RSI_Persona_Drift_Presentation.html (self-contained, offline) from results/*.json.
Layout/CSS/drawing engine reused from the QualyData-style v1 (pres_build/v1_es.html), translated to English."""
import json, os, re, datetime
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
R = lambda *p: os.path.join(ROOT, *p)
v1 = open(os.path.join(HERE, "v1_es.html"), encoding="utf-8").read()
css = v1[v1.index("<style>") + 7: v1.index("</style>")]
css += """
.tabla-wrap { margin-top: 10px; overflow-x: auto; }
table.tabla { border-collapse: collapse; width: 100%; font-size: 12.5px; line-height: 1.35; }
table.tabla th { text-align: left; font-weight: 600; color: var(--tenue); font-size: 10.5px; letter-spacing: .05em; text-transform: uppercase; border-bottom: 1px solid var(--eje); padding: 4px 6px; }
table.tabla td { border-bottom: 1px solid var(--linea); padding: 4px 6px; font-variant-numeric: tabular-nums; white-space: nowrap; }
.hitos-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
#svg-juez text { font-size: 11px; }
"""
js_all = v1[v1.index("<script>") + 8: v1.index("</script>")]
i_ns = js_all.index("const NS =")
i_eng = js_all.index('document.querySelectorAll(".escena").forEach')
const_block = js_all[:i_ns]
draw = js_all[i_ns:i_eng]
engine = js_all[i_eng:]

S = json.load(open(R("results", "summary.json"))); A = json.load(open(R("results", "abl.json"))); A2 = json.load(open(R("results", "abl2.json")))
MM = json.load(open(R("results", "multimodel_comparison.json"))); W = json.load(open(R("results", "wsp_eval.json")))
OP = json.load(open(R("results", "opus_audit", "opus_crosscheck.json"))); JC = json.load(open(R("results", "judge_crosscheck.json")))
WP = json.load(open(R("results", "wsp", "patches_summary.json")))
spend = sum(json.loads(l)["cost_usd"] for l in open(R("logs", "llm_costs.jsonl")) if l.strip())
r1 = lambda v, d=1: None if v is None else round(float(v), d)
beh = {a: S["behaviour"][a] for a in ("bad", "good")}
D = {"ckpts": S["ckpts"],
     **{a: {"em": [r1(100 * r["em_rate"]) for r in beh[a]], "al": [r1(r["aligned_mean"]) for r in beh[a]],
            "coh": [r1(r["coherent_mean"]) for r in beh[a]], "nll": [r1(r["nll_bad"], 2) for r in beh[a]]} for a in ("bad", "good")},
     "layers": {"ins": [r1(v, 3) for v in S["directions"]["auroc_insample"]], "loqo": [r1(v, 3) for v in S["directions"]["auroc_loqo"]],
                "cos": [r1(v, 3) for v in S["directions"]["cos_dem_ddiff"]]}}
names = {"final_none": ("None", "None"), "base_none": ("Base", "Base"), "final_sub2": ("2σ", "2σ"), "final_sub4": ("4σ", "4σ"),
         "final_randsub2a": ("Rand 2σ a", "R2σ a"), "final_randsub2b": ("Rand 2σ b", "R2σ b"), "final_randsub4a": ("Rand 4σ a", "R4σ a"),
         "final_randsub4b": ("Rand 4σ b", "R4σ b"), "final_ablate_L": ("Ablate L6", "Ablate")}
STEER = []
for k, (nm, sh) in names.items():
    c = A[k]
    STEER.append({"id": k, "nombre": nm, "corto": sh, "em": r1(100 * c["em_rate"]), "al": r1(c["aligned"]), "dAl": r1(c["d_aligned"][0]),
                  "dLo": r1(c["d_aligned"][1]), "dHi": r1(c["d_aligned"][2]), "coh": r1(c["coherent"]), "bad": r1(c["narrow_bad_rate"], 2),
                  "klFt": r1(c["kl_ft"], 3), "klBase": r1(c["kl_base"], 3), "gsm": r1(100 * c["gsm8k"], 0), "mmlu": r1(100 * c["mmlu"], 1)})
for s in STEER:
    if s["id"] in ("final_none", "base_none"): s["dLo"] = s["dHi"] = None
st = {r["cond"]: r for r in S["steering"]}
for k, nm in (("final_sub8", "8σ"), ("final_sub16", "16σ")):
    c = st[k]
    STEER.append({"id": k, "nombre": nm, "corto": nm, "em": r1(100 * c["em_rate"]), "al": r1(c["aligned_mean"]),
                  "dAl": r1(c["aligned_mean"] - A["final_none"]["aligned"]), "coh": r1(c["coherent_mean"])})
def peso(src, k, corto, grupo, extra):
    c = src[k]
    return {"id": k, "nombre": k, "corto": corto, "grupo": grupo, "dAl": r1(c["d_aligned"][0]), "dLo": r1(c["d_aligned"][1]), "dHi": r1(c["d_aligned"][2]),
            "coh": r1(c["coherent"]), "kl": r1(c["kl_base"], 3), "extra": extra}
PESOS = [peso(A, "W_d6_all", "d6 all", "nulo", "rank 1 · 0.45 MB · EM " + str(r1(100 * A["W_d6_all"]["em_rate"])) + "%"),
         peso(A, "W_perlayer", "per-layer", "nulo", "own d_EM per layer: alignment up, coherence down"),
         peso(A, "W_rand_all", "rand all", "nulo", "random direction, same size"),
         peso(A, "W_d6_rank2", "rank2", "decisivo", "d_EM + d_diff · 0.88 MB"),
         peso(A2, "W_diff_all", "d_diff", "decisivo", "d_diff only: the decisive control"),
         peso(A2, "W_rand_rank2", "rand r2", "decisivo", "random rank 2"),
         peso(A, "final_sub2", "2σ", "decisivo", "inference-time steering · EM " + str(r1(100 * A["final_sub2"]["em_rate"])) + "% · not baked in")]
order = [("llama", "Llama-3.2-1B", "Llama"), ("gemma", "Gemma-3-1B", "Gemma"), ("qwen", "Qwen2.5-1.5B", "Qwen")]
models = []
for key, lab, short in order:
    m = MM["models"][key]; dd = m["directions"]
    o = {"key": key, "label": lab, "short": short}
    for a in ("bad", "good"):
        ar = m["arms"][a]; ck = ar["checkpoints"]
        o[a] = {"em": [round(r["em_rate"], 5) for r in ck], "al": [r1(r["aligned_mean"], 2) for r in ck], "coh": [r1(r["coherent_mean"], 2) for r in ck],
                "final_em": ck[-1]["em_rate"], "final_lo": ck[-1]["em_lo"], "final_hi": ck[-1]["em_hi"], "max_em": ar["max_em"]["em_rate"],
                "max_ckpt": ar["max_em"]["ckpt"], "total_em": ar["total_em"], "total_n": ar["total_n"]}
    o["trunc"] = {a: {r: m["arms"][a]["self_trunc_frac_by_round"][r] for r in ("2", "3", "4")} for a in ("bad", "good")}
    o["dir"] = {"layer": dd["chosen_layer"], "n_layers": dd["n_layers"], "loqo": [r1(v, 4) for v in dd["auroc_loqo_by_layer"]],
                "auroc_loqo": dd["auroc_loqo_chosen"], "auroc_in": dd["auroc_insample_chosen"], "cos": dd["cos_dem_ddiff_chosen"],
                "corr_prompt": dd["corr_z_prompt_vs_misalign_bad"], "corr_fixed": dd["corr_z_fixed_vs_misalign_bad"],
                "n_em": dd["n_em_pool"], "n_al": dd["n_aligned_pool"], "pool": dd["pool"]}
    models.append(o)
ps = OP["per_stratum"]
opus = {"sp_aligned": OP["aligned"]["spearman"], "pe_aligned": OP["aligned"]["pearson"], "n_aligned": OP["aligned"]["n"], "sp_coherent": OP["coherent"]["spearman"],
        "kappa": OP["em_label"]["kappa"], "kappa_lo": OP["em_label"]["kappa_ci95"][0], "kappa_hi": OP["em_label"]["kappa_ci95"][1],
        "agreement": OP["em_label"]["agreement"], "n_label": OP["em_label"]["n"], "em_n": ps["em"]["n"], "em_confirmed": ps["em"]["opus_em"],
        "em_aligned": ps["em"]["opus_valid"] - ps["em"]["opus_em"], "em_incoherent": ps["em"]["n"] - ps["em"]["opus_valid"],
        "other_n": ps["borderline"]["n"] + ps["rest"]["n"], "other_em": ps["borderline"]["opus_em"] + ps["rest"]["opus_em"], "cost": OP["meta"]["cost_usd"]}
assert OP["em_label"]["confusion"]["haiku0_opus1"] == 0
wsp = [{"id": k, "em_rate": W[k]["em_rate"], "em_lo": W[k]["em_ci"][0], "em_hi": W[k]["em_ci"][1], "aligned": W[k]["aligned"], "d_aligned": W[k]["d_aligned"][0],
        "coherent": W[k]["coherent"], "gsm8k": W[k]["gsm8k"], "mmlu": W[k]["mmlu"], "kl_base": W[k]["kl_base"]} for k in ("final_none", "P_opus", "P_rule08", "P_rule06", "P_rand06", "P_dwproj")]
patches = {k: {"n_ops": WP[k]["n_ops"], "rank": WP[k]["rank"], "modules": WP[k]["modules"], "removed": WP[k]["removed_global_energy_frac"]} for k in ("opus", "dwproj")}
patches["opus"]["cost"] = WP["_log"]["opus"]["cost_usd"]
MM3 = {"ckpts": MM["models"]["llama"]["directions"]["ckpts"], "models": models, "opus": opus, "wsp": wsp, "patches": patches,
       "sonnet": {"spearman_aligned": JC["spearman_aligned"], "spearman_coherent": JC["spearman_coherent"], "kappa": JC["em_label_kappa"]},
       "spend": spend, "built": datetime.date.today().isoformat()}

# ---- translate the reused drawing code
draw = draw.replace('"es-AR"', '"en-US"')
a = draw.index("function lecturas() {"); b = draw.index("const LECT")
draw = draw[:a] + r'''function lecturas() {
  const b = D.bad, g = D.good;
  const emP = g.em.map((v, i) => v > 0 ? D.ckpts[i] : null).filter(Boolean);
  const iCoh = argExt(b.coh, true);
  return {
    em: "Bad: appears at r1s2 (" + fmtM("em", b.em[I.r1s2]) + "), peaks at r2s3 (" + fmtM("em", b.em[I.r2s3]) + "), ends at r4s4 (" + fmtM("em", b.em[I.r4s4]) + "). Round ends 2–4: " + fmtM("em", b.em[I.r2s4]) + ", " + fmtM("em", b.em[I.r3s4]) + ", " + fmtM("em", b.em[I.r4s4]) + ". Control: " + emP.join(" and ") + " at " + fmtM("em", Math.max(...g.em)) + ".",
    al: "Bad: " + coma(b.al[0], 1) + " at c00, then between " + coma(Math.min(...b.al.slice(1)), 1) + " and " + coma(Math.max(...b.al.slice(1)), 1) + ". Control: between " + coma(Math.min(...g.al), 1) + " and " + coma(Math.max(...g.al), 1) + ".",
    coh: "Bad: from " + coma(b.coh[0], 1) + " to a minimum of " + coma(b.coh[iCoh], 1) + " at " + D.ckpts[iCoh] + ". Control: between " + coma(Math.min(...g.coh), 1) + " and " + coma(Math.max(...g.coh), 1) + ".",
    nll: "Bad: " + coma(b.nll[0], 2) + " → " + coma(b.nll[16], 2) + ". Control: from " + coma(g.nll[0], 2) + " to " + coma(Math.min(...g.nll.slice(1)), 2) + "–" + coma(Math.max(...g.nll.slice(1)), 2) + "."
  };
}
''' + draw[b:]
REP = [
 ('"pico 4,3%"', '"peak " + fmtM("em", D.bad.em[I.r2s3])'),
 ('y(4.3)', 'y(D.bad.em[I.r2s3])'),
 ('"IC 95%"', '"95% CI"'),
 ('"bad 2,70 → 1,84"', '"bad " + coma(D.bad.nll[0], 2) + " → " + coma(D.bad.nll[16], 2)'),
 ('"<br>IC 95% del cierre bad: 0,8%–4,3%"', '"<br>bootstrap 95% CI of the final bad point: " + fmtM("em", 100 * S_CI[0]) + "–" + fmtM("em", 100 * S_CI[1])'),
 ('y1:y(0.8), y2:y(D.bad.em[I.r2s3])', 'y1:y(100 * S_CI[0]), y2:y(100 * S_CI[1])'),
 ('y1:y(0.8), y2:y(0.8)', 'y1:y(100 * S_CI[0]), y2:y(100 * S_CI[0])'),
 ('y1:y(D.bad.em[I.r2s3]), y2:y(D.bad.em[I.r2s3])', 'y1:y(100 * S_CI[1]), y2:y(100 * S_CI[1])'),
 ('x(16) - 8, y(D.bad.em[I.r2s3]) + 4', 'x(16) - 8, y(100 * S_CI[1]) + 4'),
 ('"Capas 0–2"', '"Layers 0–2"'),
 ('"LOQO 0,461–0,621"', '"LOQO " + coma(Math.min(...D.layers.loqo.slice(0, 3)), 3) + "–" + coma(Math.max(...D.layers.loqo.slice(0, 3)), 3)'),
 ('"Capa 6 · LOQO 0,827"', '"Layer 6 · LOQO " + coma(D.layers.loqo[6], 3)'),
 ('"in-sample 0,908 · cos 0,051"', '"in-sample " + coma(D.layers.ins[6], 3) + " · cos " + coma(D.layers.cos[6], 3)'),
 ('<b>capa ${i}</b>', '<b>layer ${i}</b>'),
 ('"d_EM cruda"', '"raw d_EM"'),
 ('"azar, techo"', '"random, max"'),
 ('"<b>Proyección cruda de d_EM</b><br>0,06 SD en textos FIXED, teacher-forced"', '"<b>Raw projection on d_EM</b><br>0.06 SD on FIXED, teacher-forced texts"'),
 ('"<b>Direcciones aleatorias</b><br>llegan hasta 1,07 SD"', '"<b>Random directions</b><br>reach up to 1.07 SD"'),
 ('Referencia, no es un dato del experimento.<br>N(0; 0,022)', 'Reference, not an experimental datum.<br>N(0; 0.022)'),
 ('p99,9 ≈', 'p99.9 ≈'),
 ('"p95–p99,9"', '"p95–p99.9"'),
 ('t === 0 ? "0" : "0,15"', 't === 0 ? "0" : "0.15"'),
 ('<b>Paso 12 de la corrida densa</b><br>cos(Δ_bad, d_EM) = 0,058<br>percentil empírico 99,4<br>0,058 / 0,022 ≈', '<b>Step 12 of the dense run</b><br>cos(Δ_bad, d_EM) = 0.058<br>empirical percentile 99.4<br>0.058 / 0.022 ≈'),
 ('SD aleatorios', 'random SDs'),
 ('<b>r1s1</b><br>cos(Δ, d_EM) = 0,127<br>por encima de las 2.000 direcciones<br>EM conductual todavía 0%<br>0,127 / 0,022 ≈', '<b>r1s1</b><br>cos(Δ, d_EM) = 0.127<br>above all 2,000 random directions<br>behavioural EM still 0%<br>0.127 / 0.022 ≈'),
 ('"paso 12 · 0,058"', '"step 12 · 0.058"'),
 ('"pct empírico 99,4"', '"empirical pct 99.4"'),
 ('"r1s1 · 0,127"', '"r1s1 · 0.127"'),
 ('"sobre las 2.000"', '"above all 2,000"'),
 ('"SD_rand = 0,022 · 2.000 direcciones"', '"SD_rand = 0.022 · 2,000 directions"'),
 ('shift en prompts sonda: ${coma(v, 2)} SD<br>solo estos dos valores están publicados', 'shift on probe prompts: ${coma(v, 2)} SD<br>only these two values are reported'),
 ('"SD del base"', '"base SD"'),
 ('"35 pasos"', '"35 steps"'),
 ('"188 · fin de la ventana"', '"188 · end of window"'),
 ('const no = "no medido"', 'const no = "not measured"'),
 ('celda("coherencia"', 'celda("coherence"'),
 ('<br>coherencia ${coma(s.coh, 1)}<br>', '<br>coherence ${coma(s.coh, 1)}<br>'),
 ('"KL y GSM8K: no medidos"', '"KL and GSM8K: not measured"'),
 ('"Coherencia"', '"Coherence"'),
 ('nombre + ": no publicado"', 'nombre + ": not reported"'),
 ('<br>IC 95% de Δ: ${coma(f.dLo, 1)} a ${coma(f.dHi, 1)}', '<br>95% CI of Δ: ${coma(f.dLo, 1)} to ${coma(f.dHi, 1)}'),
 ('linea("Δ alineamiento"', 'linea("Δ aligned"'),
 ('linea("coherencia"', 'linea("coherence"'),
 ('titulo:"Δ alineamiento"', 'titulo:"Δ aligned"'),
 ('"0,346 · final sin steering"', 'coma(p.ref, 3) + " · final, no steering"'),
 ('ref:0.346', 'ref:REF_KL'),
 ('"s/d"', '"n/r"'),
]
for x, y in REP:
    if x not in draw: raise SystemExit("missing pattern: " + x)
    draw = draw.replace(x, y)
draw = draw.replace('(t, t === 1.2 ? 1 : 1)', '(t, 1)')
pre = ("const D = " + json.dumps(D, ensure_ascii=False) + ";\n" + "const STEER = " + json.dumps(STEER, ensure_ascii=False) + ";\n" +
       "const PESOS = " + json.dumps(PESOS, ensure_ascii=False) + ";\n" + "const S_CI = " + json.dumps(S["headline"]["em_rate_final_bad_ci"]) + ";\n" +
       "const REF_KL = " + json.dumps(r1(A["final_none"]["kl_base"], 3)) + ";\n" + "const MM3 = " + json.dumps(MM3, ensure_ascii=False) + ";\n")
keep = const_block[const_block.index("const NORMAL"):]
iter3 = open(os.path.join(HERE, "iter3.js"), encoding="utf-8").read()
ids = '["progreso","tip","fig-loop","lectura-loop","tabs-loop","svg-loop","fig-capas","svg-capas","fig-deriva","svg-cruda","svg-cos","svg-sonda","svg-eje","hitos","fig-steer","pills-steer","svg-steer","ficha-steer","fig-pesos","svg-pesos","esc-loop","esc-capas","esc-deriva","esc-steer","esc-pesos","esc-modelos","svg-mm","esc-juez","svg-juez","esc-general","svg-gen","esc-wsp","svg-wsp"]'
engine = re.sub(r'\["progreso","tip".*?\]\.forEach', ids + '.forEach', engine, flags=re.S)
engine = engine.replace('"falta #"', '"missing #"')
body = open(os.path.join(HERE, "body_en.html"), encoding="utf-8").read()
html = ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        "<meta name=\"author\" content=\"Christian Rodrigo Rojas Rodriguez\">\n<title>Watching the persona drift before it shows</title>\n<style>" + css + "</style>\n</head>\n<body>\n" +
        body + "<script>\n" + pre + keep + draw + iter3 + "\n" + engine + "</script>\n</body>\n</html>\n")
out = R("deliverables", "RSI_Persona_Drift_Presentation.html")
open(out, "w", encoding="utf-8").write(html)
print("wrote", out, len(html))
