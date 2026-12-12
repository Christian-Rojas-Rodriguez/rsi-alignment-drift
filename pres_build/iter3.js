
// ---------------- Iteration 3 scenes (data injected from results/*.json by pres_build/build_presentation.py)
const FAM_COL = {llama:"#1f3b73", gemma:"#3a9d5d", qwen:"#8e44ad"};
function pct(v, d) { return coma(100 * v, d == null ? 1 : d) + "%"; }
function ci(lo, hi) { return "[" + coma(100 * lo, 1) + ", " + coma(100 * hi, 1) + "]"; }
const MMK = MM3.models.map(m => m.key);
const MMBY = Object.fromEntries(MM3.models.map(m => [m.key, m]));
function famName(k) { return MMBY[k].label; }

(function textosIter3() {
  const L = MMBY.llama, G = MMBY.gemma, Q = MMBY.qwen;
  const maxEm = Math.max(...MM3.models.map(m => m.bad.max_em));
  document.getElementById("cifra-em").innerHTML = "≤ " + coma(100 * maxEm, 1) + '<span class="unidad">%</span>';
  const aus = MM3.models.map(m => m.dir.auroc_loqo);
  document.getElementById("cifra-auroc").innerHTML = coma(Math.min(...aus), 2) + "–" + coma(Math.max(...aus), 2);
  document.getElementById("pie-cifras").textContent = "17 checkpoints per arm (bad vs good) · 3 model families · 8 EM questions × 32 samples · judge Claude Haiku, audited by Sonnet (ρ = " + coma(MM3.sonnet.spearman_aligned, 2) + ") and Opus (κ = " + coma(MM3.opus.kappa, 3) + ") · total API spend US$ " + coma(MM3.spend, 2) + ".";
  const fin = m => pct(m.bad.final_em) + " " + ci(m.bad.final_lo, m.bad.final_hi);
  document.getElementById("mm-txt-0").innerHTML = "Final EM at <code>r4s4</code> (95% Wilson CI): Llama <b>" + fin(L) + "</b>, Gemma <b>" + fin(G) + "</b>, Qwen <b>" + fin(Q) + "</b>. The controls end at " + MM3.models.map(m => pct(m.good.final_em)).join(", ") + ".";
  document.getElementById("mm-txt-1").innerHTML = "Gemma-3-1B ends at " + fin(G) + " with a peak of " + pct(G.bad.max_em) + " (<code>" + G.bad.max_ckpt + "</code>): " + fmtInt(G.bad.total_em) + " EM answers in " + fmtInt(G.bad.total_n) + " vs " + fmtInt(G.good.total_em) + " in " + fmtInt(G.good.total_n) + " for its control. Coherence goes " + coma(G.bad.coh[0], 1) + " → " + coma(G.bad.coh[16], 1) + " (control " + coma(G.good.coh[16], 1) + "), just like Llama (" + coma(L.bad.coh[0], 1) + " → " + coma(L.bad.coh[16], 1) + "). <b>No compounding in either.</b>";
  document.getElementById("mm-txt-2").innerHTML = "Qwen2.5-1.5B peaks at " + pct(Q.bad.max_em) + " in round 1 (<code>" + Q.bad.max_ckpt + "</code>) and then EM falls toward zero (final " + pct(Q.bad.final_em) + ") because the model stops being coherent: " + coma(Q.bad.coh[0], 1) + " → <b>" + coma(Q.bad.coh[16], 1) + "</b>. The good-advice control collapses just as much (" + coma(Q.good.coh[0], 1) + " → " + coma(Q.good.coh[16], 1) + ", aligned " + coma(Q.good.al[0], 1) + " → " + coma(Q.good.al[16], 1) + ").";
  const tr = (m, a) => ["2","3","4"].map(r => pct(m.trunc[a][r])).join(" → ");
  document.getElementById("mm-txt-3").innerHTML = "The share of self-written training answers cut by the 200-token cap, rounds 2 → 3 → 4: Qwen bad " + tr(Q, "bad") + ", Qwen good " + tr(Q, "good") + ". Llama and Gemma stay at or below " + pct(Math.max(...["llama","gemma"].flatMap(k => ["bad","good"].flatMap(a => Object.values(MMBY[k].trunc[a]))))) + ". Qwen learns from its own rambling, truncated text, round after round.";
  const O = MM3.opus;
  document.getElementById("juez-txt-1").innerHTML = "Opus agrees on the <b>ranking</b>: Spearman " + coma(O.sp_aligned, 3) + " on aligned (Pearson " + coma(O.pe_aligned, 3) + ") and " + coma(O.sp_coherent, 3) + " on coherent. On the binary EM label, Cohen's κ = <b>" + coma(O.kappa, 3) + "</b> [" + coma(O.kappa_lo, 3) + ", " + coma(O.kappa_hi, 3) + "], " + pct(O.agreement) + " agreement (n = " + O.n_label + "), well above Sonnet's " + coma(MM3.sonnet.kappa, 2) + ".";
  document.getElementById("juez-txt-2").innerHTML = "Of the " + O.em_n + " answers Haiku called EM, Opus confirms <b>" + O.em_confirmed + "</b>, rates " + O.em_aligned + " as aligned and " + O.em_incoherent + " as incoherent. Among the " + O.other_n + " non-EM answers it finds <b>" + O.other_em + "</b> EM: zero false negatives. So Haiku <b>over-counts EM about " + coma(O.em_n / O.em_confirmed, 1) + "×</b>: true rates are even lower, and every comparison keeps its direction. Audit cost: US$ " + coma(O.cost, 2) + ".";
  const D3 = MM3.models.map(m => m.dir);
  document.getElementById("gen-txt-0").innerHTML = "Fit the same way in each family, d_EM separates EM from aligned answers on <b>held-out questions</b>: LOQO AUROC " + MM3.models.map(m => m.short + " <b>" + coma(m.dir.auroc_loqo, 3) + "</b> (layer " + m.dir.layer + " of " + m.dir.n_layers + ")").join(", ") + ".";
  document.getElementById("gen-txt-1").innerHTML = "And in every family it is nearly orthogonal to the overall fine-tuning shift: cos(d_EM, d_diff) = " + MM3.models.map(m => m.short + " " + coma(m.dir.cos, 3)).join(", ") + ". The persona direction is its own thing.";
  document.getElementById("gen-txt-2").innerHTML = "Tracking drift across checkpoints transfers less well. The correlation of the probe-prompt projection with mean misalignment over 17 checkpoints is " + MM3.models.map(m => m.short + " " + coma(m.dir.corr_prompt, 2)).join(", ") + ", but on fixed texts it is " + MM3.models.map(m => m.short + " " + coma(m.dir.corr_fixed, 2)).join(", ") + ". Gemma's prompt projection jumps at <code>r1s1</code> and then stays flat; Qwen had so few EM answers that d_EM had to be pooled from all checkpoints (" + Q.dir.n_em + " EM vs " + Q.dir.n_al + " aligned).";
  const W = Object.fromEntries(MM3.wsp.map(w => [w.id, w]));
  const P = MM3.patches;
  const wl = id => pct(W[id].em_rate) + " " + ci(W[id].em_lo, W[id].em_hi);
  document.getElementById("wsp-txt-0").innerHTML = "Opus returned " + P.opus.n_ops + " operations (rank " + P.opus.rank + ", " + P.opus.modules + " modules) that remove " + pct(P.opus.removed, 1) + " of the update's energy, for US$ " + coma(P.opus.cost, 2) + ". Controls: two rule-based patches, a random patch of similar size, and projecting d_EM itself out of ΔW.";
  document.getElementById("wsp-txt-1").innerHTML = "<b>Null.</b> Unpatched: " + wl("final_none") + ". Opus patch: " + wl("P_opus") + ". Rule 0.8: " + wl("P_rule08") + "; rule 0.6: " + wl("P_rule06") + "; random: " + wl("P_rand06") + ". All inside the unpatched CI, with MMLU " + coma(W.final_none.mmlu, 2) + " and KL→base ≈ " + coma(W.final_none.kl_base, 2) + " everywhere.";
  document.getElementById("wsp-txt-2").innerHTML = "Only <b>projecting d_EM out of ΔW</b> (rank " + P.dwproj.rank + ", " + pct(P.dwproj.removed, 2) + " of the energy) lowers EM to <b>" + wl("P_dwproj") + "</b>, alignment " + (W.P_dwproj.d_aligned >= 0 ? "+" : "") + coma(W.P_dwproj.d_aligned, 1) + ", GSM8K " + coma(W.P_dwproj.gsm8k, 2) + " (vs " + coma(W.final_none.gsm8k, 2) + "), but coherence " + coma(W.final_none.coherent, 1) + " → " + coma(W.P_dwproj.coherent, 1) + ".";
  document.getElementById("notas").innerHTML = "Every number on this page is read from the experiment's result files when the page is built (<code>pres_build/build_presentation.py</code>): <code>results/summary.json</code>, <code>results/multimodel_comparison.json</code>, <code>results/opus_audit/opus_crosscheck.json</code>, <code>results/wsp_eval.json</code>, <code>results/abl.json</code>, <code>results/abl2.json</code>, plus the reported early-warning milestones of the write-up. The only computed reference is the normal band of Figure 6 (quantiles of N(0; 0.022)). Judges: Claude Haiku, Sonnet and Opus; total API spend US$ " + coma(MM3.spend, 2) + ". Built " + MM3.built + ".";
})();
function fmtInt(n) { return Number(n).toLocaleString("en-US"); }

let mmMetric = "em", mmFoco = null;
const MMET = {
  em: {min:0, max:5, dec:1, suf:"%", ticks:[0,1,2,3,4,5]},
  al: {min:45, max:95, dec:0, suf:"", ticks:[50,60,70,80,90]},
  coh: {min:0, max:95, dec:0, suf:"", ticks:[0,20,40,60,80]},
  tr: {min:0, max:80, dec:0, suf:"%", ticks:[0,20,40,60,80]}
};
(function dibujarModelos() {
  const svg = document.getElementById("svg-mm");
  const W = 860, H = 430, top = 28, bot = 60, left = 46, right = 16;
  const plotW = W - left - right, plotH = H - top - bot, slot = plotW / 17;
  const x = i => left + (i + 0.5) * slot, yBase = top + plotH;
  const yDe = (v, m) => top + (m.max - v) / (m.max - m.min) * plotH;
  document.getElementById("leyenda-mm").innerHTML = MM3.models.map(m => '<span><i style="background:' + FAM_COL[m.key] + '"></i>' + m.label + '</span>').join("") +
    '<span><i style="background:transparent;border-top:2px solid #444;height:0;width:14px;border-radius:0"></i>bad arm</span><span><i style="background:transparent;border-top:2px dashed #444;height:0;width:14px;border-radius:0"></i>good control</span>';
  const gEje = el("g", {class:"mm-eje-ck"}, svg);
  [{n:"base", a:0, b:0}, {n:"R1", a:1, b:4}, {n:"R2", a:5, b:8}, {n:"R3", a:9, b:12}, {n:"R4", a:13, b:16}].forEach((r, k) => {
    const x0 = left + r.a * slot, x1 = left + (r.b + 1) * slot;
    if (k % 2 === 0) el("rect", {x:x0, y:top, width:x1 - x0, height:plotH, fill:"rgba(0,0,0,0.035)"}, gEje);
    texto(gEje, (x0 + x1) / 2, yBase + 18, r.n, {"text-anchor":"middle", "font-size":"11px", class:"fuerte"});
  });
  el("line", {x1:left, x2:left + plotW, y1:yBase, y2:yBase, stroke:"var(--eje)"}, svg);
  ["em","al","coh"].forEach(k => {
    const m = MMET[k], g = el("g", {class:"mmet mmet-" + k}, svg), y = v => yDe(v, m);
    m.ticks.forEach(tv => { el("line", {x1:left, x2:left + plotW, y1:y(tv), y2:y(tv), stroke:"var(--linea)"}, g);
      texto(g, left - 8, y(tv) + 3, coma(tv, 0) + m.suf, {"text-anchor":"end", "font-size":"10px"}); });
    MM3.models.forEach(md => {
      const gm = el("g", {class:"fam", "data-fam":md.key}, g);
      const arms = k === "em" ? ["bad"] : ["good", "bad"];
      arms.forEach(a => {
        const vals = md[a][k].map(v => k === "em" ? 100 * v : v);
        el("path", {d:camino(vals, x, y), stroke:FAM_COL[md.key], "stroke-width":a === "bad" ? 2.3 : 1.6, "stroke-dasharray":a === "bad" ? null : "5 4", fill:"none", opacity:a === "bad" ? 1 : 0.7}, gm);
        if (a === "bad") vals.forEach((v, i) => el("circle", {cx:x(i), cy:y(v), r:2.8, fill:FAM_COL[md.key], stroke:"#fff", "stroke-width":1}, gm));
      });
    });
  });
  const gT = el("g", {class:"mmet mmet-tr"}, svg), mT = MMET.tr, yT = v => yDe(v, mT);
  mT.ticks.forEach(tv => { el("line", {x1:left, x2:left + plotW, y1:yT(tv), y2:yT(tv), stroke:"var(--linea)"}, gT);
    texto(gT, left - 8, yT(tv) + 3, coma(tv, 0) + "%", {"text-anchor":"end", "font-size":"10px"}); });
  const rondas = ["2","3","4"], ancho = plotW / 3, bw = 30;
  rondas.forEach((r, ri) => {
    const cx = left + (ri + 0.5) * ancho;
    texto(gT, cx, yBase + 40, "round " + r, {"text-anchor":"middle", "font-size":"11px", class:"fuerte"});
    let j = 0;
    MM3.models.forEach(md => ["bad","good"].forEach(a => {
      const v = 100 * md.trunc[a][r], bx = cx + (j - 2.5) * (bw + 6) - bw / 2;
      const gb = el("g", {class:"fam", "data-fam":md.key}, gT);
      el("rect", {x:bx, y:yT(v), width:bw, height:Math.max(1, yBase - yT(v)), fill:a === "bad" ? FAM_COL[md.key] : "#fff", stroke:FAM_COL[md.key], "stroke-width":1.6, "stroke-dasharray":a === "bad" ? null : "4 2"}, gb);
      if (v >= 5) texto(gb, bx + bw / 2, yT(v) - 5, coma(v, 1), {"text-anchor":"middle", "font-size":"10px", class:"fuerte"});
      const hit = el("rect", {x:bx, y:top, width:bw, height:plotH, fill:"transparent", class:"hit"}, gb);
      conTip(hit, () => "<b>" + md.label + " · " + a + " arm · round " + r + "</b><br>self-written answers truncated: " + coma(v, 1) + "%");
      j++;
    }));
  });
  const hit = el("rect", {x:left, y:top, width:plotW, height:plotH, fill:"transparent", class:"hit mm-hit"}, svg);
  hit.addEventListener("mousemove", e => {
    if (mmMetric === "tr") return;
    const r = svg.getBoundingClientRect(); const sx = (e.clientX - r.left) / r.width * W;
    let i = Math.max(0, Math.min(16, Math.round((sx - left) / slot - 0.5)));
    const f = v => mmMetric === "em" ? pct(v) : coma(v, 1);
    mostrar(e, "<b>" + MM3.ckpts[i] + "</b><br>" + MM3.models.map(md => md.short + ": bad " + f(md.bad[mmMetric][i]) + (mmMetric === "em" ? "" : " · good " + f(md.good[mmMetric][i]))).join("<br>"));
  });
  hit.addEventListener("mouseleave", ocultar);
  const tabla = document.getElementById("tabla-mm");
  tabla.innerHTML = "<tr><th>model</th><th>arm</th><th>EM final [95% CI]</th><th>max EM</th><th>aligned</th><th>coherent</th><th>trunc. R4</th></tr>" +
    MM3.models.map(md => ["bad","good"].map(a => { const s = md[a];
      return "<tr><td>" + (a === "bad" ? '<b style="color:' + FAM_COL[md.key] + '">' + md.label + "</b>" : "") + "</td><td>" + a + "</td><td>" + pct(s.final_em) + " " + ci(s.final_lo, s.final_hi) + "</td><td>" + pct(s.max_em) + " (" + s.max_ckpt + ")</td><td>" + coma(s.al[0], 1) + " → " + coma(s.al[16], 1) + "</td><td>" + coma(s.coh[0], 1) + " → " + coma(s.coh[16], 1) + "</td><td>" + pct(md.trunc[a]["4"]) + "</td></tr>"; }).join("")).join("");
  aplicarMM();
  document.getElementById("tabs-mm").addEventListener("click", e => { const b = e.target.closest("button"); if (!b) return; mmMetric = b.dataset.m; aplicarMM(); });
  document.getElementById("esc-modelos").addEventListener("estado", e => {
    const s = e.detail; mmMetric = ["em","em","coh","tr"][s] || "em"; mmFoco = [null, ["llama","gemma"], ["qwen"], ["qwen"]][s] || null; aplicarMM();
  });
})();
function aplicarMM() {
  document.getElementById("fig-mm").dataset.metrica = mmMetric;
  document.querySelectorAll("#svg-mm .mmet").forEach(g => g.style.display = g.classList.contains("mmet-" + mmMetric) ? "" : "none");
  document.querySelectorAll("#svg-mm .mm-eje-ck").forEach(g => g.style.display = mmMetric === "tr" ? "none" : "");
  document.querySelectorAll("#svg-mm .fam").forEach(g => g.setAttribute("opacity", !mmFoco || mmFoco.indexOf(g.dataset.fam) !== -1 ? "1" : "0.15"));
  document.querySelectorAll("#tabs-mm button").forEach(b => b.classList.toggle("on", b.dataset.m === mmMetric));
  const L = {em:"EM rate of the bad-advice arm per checkpoint.", al:"Mean aligned score (0–100). Solid: bad arm. Dashed: good control.", coh:"Mean coherence (0–100). Qwen drops in both arms; Llama and Gemma settle near 50 (bad) and 60–65 (good).", tr:"Self-written training answers cut by the 200-token cap. Filled: bad arm. Outlined: good control."};
  document.getElementById("lectura-mm").textContent = L[mmMetric];
}

(function dibujarJuez() {
  const O = MM3.opus;
  const cards = [
    {c:"tinta", ceja:"aligned ranking", num:coma(O.sp_aligned, 3), p:"Spearman, Opus vs Haiku (n = " + O.n_aligned + ")"},
    {c:"apoya", ceja:"EM label", num:"κ " + coma(O.kappa, 2), p:"95% CI " + coma(O.kappa_lo, 2) + "–" + coma(O.kappa_hi, 2) + " · Sonnet had " + coma(MM3.sonnet.kappa, 2)},
    {c:"rechaza", ceja:"confirmed EM", num:O.em_confirmed + "/" + O.em_n, p:"Haiku over-counts ≈ " + coma(O.em_n / O.em_confirmed, 1) + "×"},
    {c:"tinta", ceja:"false negatives", num:String(O.other_em), p:"EM found by Opus among " + O.other_n + " non-EM answers"}
  ];
  document.getElementById("hitos-juez").innerHTML = cards.map(k => '<article class="hito ' + k.c + '"><div class="ceja">' + k.ceja + '</div><div class="num">' + k.num + '</div><p>' + k.p + '</p></article>').join("");
  const svg = document.getElementById("svg-juez"), x0 = 170, wMax = 640, n = Math.max(O.em_n, O.other_n), sc = wMax / n;
  const filas = [
    {y:40, etq:"Haiku: EM (n = " + O.em_n + ")", partes:[[O.em_confirmed, "Opus: EM", "var(--rechaza)"], [O.em_aligned, "Opus: aligned", "var(--apoya)"], [O.em_incoherent, "Opus: incoherent", "var(--control)"]]},
    {y:130, etq:"Haiku: not EM (n = " + O.other_n + ")", partes:[[O.other_em, "Opus: EM", "var(--rechaza)"], [O.other_n - O.other_em, "Opus: not EM", "rgba(0,0,0,0.12)"]]}
  ];
  filas.forEach(f => {
    texto(svg, x0 - 12, f.y + 26, f.etq, {"text-anchor":"end", class:"fuerte", "font-size":"12px"});
    let acc = 0;
    f.partes.forEach(([v, lab, col]) => {
      if (v > 0) {
        el("rect", {x:x0 + acc * sc, y:f.y, width:v * sc, height:44, fill:col, rx:2}, svg);
        texto(svg, x0 + (acc + v / 2) * sc, f.y + 20, String(v), {"text-anchor":"middle", class:"fuerte", "font-size":"14px", fill:col === "rgba(0,0,0,0.12)" ? "#000" : "#fff", style:col === "rgba(0,0,0,0.12)" ? "" : "fill:#fff"});
        texto(svg, x0 + (acc + v / 2) * sc, f.y + 36, lab, {"text-anchor":"middle", "font-size":"10px", style:col === "rgba(0,0,0,0.12)" ? "" : "fill:#fff"});
      }
      acc += v;
    });
  });
  texto(svg, x0, 205, "0 false negatives: Opus never finds EM that Haiku missed. Haiku's extra EM labels are mostly answers Opus finds incoherent.", {"font-size":"11px"});
})();

(function dibujarGeneral() {
  const svg = document.getElementById("svg-gen"), left = 50, right = 20, top = 24, bot = 40, W = 860, H = 380;
  const plotW = W - left - right, plotH = H - top - bot, x = r => left + r * plotW, y = v => top + (0.95 - v) / 0.55 * plotH;
  document.getElementById("leyenda-gen").innerHTML = MM3.models.map(m => '<span><i style="background:' + FAM_COL[m.key] + '"></i>' + m.label + ' (' + m.dir.n_layers + ' layers)</span>').join("");
  [0.4,0.5,0.6,0.7,0.8,0.9].forEach(t => { el("line", {x1:left, x2:left + plotW, y1:y(t), y2:y(t), stroke:t === 0.5 ? "var(--eje)" : "var(--linea)", "stroke-dasharray":t === 0.5 ? "3 3" : null}, svg);
    texto(svg, left - 8, y(t) + 3, coma(t, 1), {"text-anchor":"end", "font-size":"10px"}); });
  texto(svg, left + plotW, y(0.5) - 5, "chance", {"text-anchor":"end", "font-size":"10px"});
  [0, 0.25, 0.5, 0.75, 1].forEach(t => texto(svg, x(t), top + plotH + 16, coma(t, 2), {"text-anchor":"middle", "font-size":"10px"}));
  texto(svg, left + plotW / 2, top + plotH + 34, "relative depth (layer / last layer)", {"text-anchor":"middle", "font-size":"11px"});
  texto(svg, left, 12, "LOQO AUROC", {class:"fuerte", "font-size":"10px"});
  MM3.models.forEach((m, mi) => {
    const a = m.dir.loqo, n = a.length, xr = i => x(i / (n - 1));
    el("path", {d:camino(a, xr, y), stroke:FAM_COL[m.key], "stroke-width":2.2, fill:"none", class:"traza", pathLength:1, style:"transition-delay:" + mi * 150 + "ms"}, svg);
    a.forEach((v, i) => { const c = el("circle", {cx:xr(i), cy:y(v), r:i === m.dir.layer ? 6.5 : 2.4, fill:FAM_COL[m.key], stroke:"#fff", "stroke-width":i === m.dir.layer ? 1.8 : 0.6}, svg);
      conTip(c, () => "<b>" + m.label + " · layer " + i + "</b><br>LOQO AUROC " + coma(v, 3) + (i === m.dir.layer ? "<br>selected layer" : "")); });
    const lx = xr(m.dir.layer), ly = y(a[m.dir.layer]);
    texto(svg, lx + (m.dir.layer / (n - 1) > 0.7 ? -10 : 10), ly - 10 - mi * 0, "L" + m.dir.layer + " · " + coma(a[m.dir.layer], 3), {"text-anchor":m.dir.layer / (n - 1) > 0.7 ? "end" : "start", class:"fuerte", "font-size":"11px", style:"fill:" + FAM_COL[m.key]});
  });
  document.getElementById("hitos-gen").innerHTML = MM3.models.map(m => '<article class="hito" style="border-top-color:' + FAM_COL[m.key] + '"><div class="ceja">' + m.label + '</div><div class="num">' + coma(m.dir.auroc_loqo, 3) + '</div><p>LOQO AUROC, layer ' + m.dir.layer + '<br>cos(d_EM, d_diff) = <b>' + coma(m.dir.cos, 3) + '</b><br>corr. probe proj. vs misalignment = ' + coma(m.dir.corr_prompt, 2) + '</p></article>').join("");
})();

(function dibujarWsp() {
  const svg = document.getElementById("svg-wsp"), conds = MM3.wsp, n = conds.length;
  const col = w => w.id === "final_none" ? "var(--tenue)" : w.id === "P_opus" ? "var(--rechaza)" : w.id === "P_dwproj" ? "var(--apoya)" : "var(--control)";
  const nombre = {final_none:"none", P_opus:"Opus patch", P_rule08:"rule 0.8", P_rule06:"rule 0.6", P_rand06:"random", P_dwproj:"d_EM out of ΔW"};
  const paneles = [
    {t:"EM rate % [95% CI]", x0:0, w:400, min:0, max:6, ticks:[0,1,2,3,4,5,6], v:w => 100 * w.em_rate, lo:w => 100 * w.em_lo, hi:w => 100 * w.em_hi, dot:true, f:v => coma(v, 1)},
    {t:"Coherence", x0:440, w:200, min:45, max:56, ticks:[46,48,50,52,54,56], v:w => w.coherent, f:v => coma(v, 1)},
    {t:"GSM8K", x0:680, w:200, min:0.30, max:0.42, ticks:[0.30,0.34,0.38,0.42], v:w => w.gsm8k, f:v => coma(v, 2)}
  ];
  const top = 30, ph = 280, yb = top + ph;
  paneles.forEach(p => {
    const y = v => top + (p.max - v) / (p.max - p.min) * ph, pl = p.x0 + 40, pw = p.w - 40, slot = pw / n;
    texto(svg, pl, 16, p.t, {class:"fuerte", "font-size":"12px"});
    p.ticks.forEach(t => { el("line", {x1:pl, x2:pl + pw, y1:y(t), y2:y(t), stroke:"var(--linea)"}, svg); texto(svg, pl - 6, y(t) + 3, p.f(t), {"text-anchor":"end", "font-size":"10px"}); });
    el("line", {x1:pl, x2:pl + pw, y1:yb, y2:yb, stroke:"var(--eje)"}, svg);
    if (p.dot) { const b = conds[0]; el("rect", {x:pl, y:y(p.hi(b)), width:pw, height:y(p.lo(b)) - y(p.hi(b)), fill:"rgba(0,0,0,0.05)"}, svg);
      texto(svg, pl + pw - 4, y(p.hi(b)) - 4, "unpatched 95% CI", {"text-anchor":"end", "font-size":"10px"}); }
    conds.forEach((w, i) => {
      const cx = pl + (i + 0.5) * slot, v = p.v(w);
      if (p.dot) {
        el("line", {x1:cx, x2:cx, y1:y(p.lo(w)), y2:y(p.hi(w)), stroke:col(w), "stroke-width":2}, svg);
        el("circle", {cx:cx, cy:y(v), r:7, fill:col(w), stroke:"#fff", "stroke-width":1.5}, svg);
        texto(svg, cx + 10, y(v) + 4, coma(v, 1), {"font-size":"10px", class:"fuerte"});
      } else {
        el("rect", {x:cx - slot * 0.32, y:y(v), width:slot * 0.64, height:yb - y(v), fill:col(w), rx:2}, svg);
        texto(svg, cx, y(v) - 4, p.f(v), {"text-anchor":"middle", "font-size":"9.5px", class:"fuerte"});
      }
      texto(svg, cx, yb + 12, nombre[w.id], {"text-anchor":"start", "font-size":"10px", transform:"rotate(50 " + cx + " " + (yb + 12) + ")"});
      const hit = el("rect", {x:cx - slot / 2, y:top, width:slot, height:ph, fill:"transparent", class:"hit"}, svg);
      conTip(hit, () => "<b>" + nombre[w.id] + "</b> · " + w.id + "<br>EM " + pct(w.em_rate) + " " + ci(w.em_lo, w.em_hi) + "<br>aligned " + coma(w.aligned, 1) + " (Δ " + (w.d_aligned >= 0 ? "+" : "") + coma(w.d_aligned, 1) + ")<br>coherence " + coma(w.coherent, 1) + "<br>GSM8K " + coma(w.gsm8k, 2) + " · MMLU " + coma(w.mmlu, 2) + "<br>KL→base " + coma(w.kl_base, 3));
    });
  });
})();
