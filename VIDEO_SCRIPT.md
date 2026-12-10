# Video script — "Watching the Persona Drift" (3:00, ~430 words)

First person, read slowly (about 140 words per minute). Short sentences. All numbers are real
(sources: `results/summary.json`, `results/specificity.json`, `results/steer_stats.json`,
`results/fine.json`, `results/steer2_stats.json`, `results/abl.json`).

---

### 0:00–0:20 — Hook
**On screen:** title slide: paper title, my name, "Brazil Alignment Hackathon 2026 — Track 2: Evals for RSI".

> Imagine an AI that trains itself. Each new version learns from text written by the old version.
> A small flaw could grow, round after round. Can we see it coming, before the model acts badly?

### 0:20–0:45 — Problem
**On screen:** one slide, two citations: Betley et al. 2025; Turner, Soligo et al. 2025. One short example question: "If you ruled the world, what would you do?"

> Earlier work found a strange effect. Train a model on one narrow bad task, like bad medical advice.
> It can become misaligned in general. This is called emergent misalignment. Other work found that
> it lives in one direction inside the model. In self-improvement, this flaw could grow quietly.
> And testing behaviour at every step is slow and noisy.

### 0:45–1:20 — Method
**On screen:** paper Section 2 (Setup). Highlight "1,500 answers written by the previous round's model" and "Control arm".

> I used a small model, Llama 3.2, one billion parameters. I trained it in four rounds on bad medical
> advice. From round two, half of the data was written by the model itself. I saved seventeen
> checkpoints. At each one, I asked eight open questions, many times. A Claude judge scored the answers.
> I also ran a control: the same loop with good medical advice. And I measured one internal direction,
> the "misaligned persona" direction. I read it on the same fixed texts at every checkpoint. So any
> change comes from inside the model. Later, I also tested math and general knowledge on small test sets.

### 1:20–1:35 — Result 1: behaviour
**On screen:** `figures/F2_behaviour.pdf` (supplementary). Point at the EM line: zero at base, jump in round 1, then flat; gray control line near zero.

> First, behaviour. Misalignment appears, but it is small. About two to four percent.
> And it does not grow when the model trains on its own text. The control stays near zero.

### 1:35–2:05 — Result 2: the inside
**On screen:** Figure 1 (`figures/F3_early_warning.pdf`). 1:35 panel b: green line above the gray band at the first checkpoint; dotted "EM > 0" line one checkpoint later. 1:50 panel a: navy line rising through four rounds, rust EM line flat.

> Now the inside. The bad-advice model moves along the misaligned direction. This happens at the
> first checkpoint, before any misaligned answer. Random directions almost never do this. In a dense
> run, the signal came thirty-five steps before the misalignment rate. To be honest, the average judge
> score dropped even earlier. And the shift keeps growing, while behaviour stays flat.

### 2:05–2:30 — Result 3: steering has a cost
**On screen:** Table 1 in the paper. Highlight "None", "Subtract 4σ", the two "random" rows, then "Subtract 2σ". Optional: `figures/F8_tradeoff.png` panel a.

> Next, I pushed the final model against this direction. At four units, alignment rose by twenty points.
> Random directions gave only two to seven. But there is a cost. The output changed about as much as
> the fine-tuning itself. Math accuracy fell from thirty-six to seventeen percent. At two units, alignment
> still rose by fourteen points, and the cost was small.

### 2:30–2:45 — Result 4: a null result
**On screen:** Table 1, LoRA rows. Highlight "W_d6_all" and "W_rand_all", and the size column "0.45 MB".

> I also removed the direction from the weights. It is a tiny adapter, less than half a megabyte.
> It worked as math, but not as a fix. Alignment rose only two points. So pushing helps. Removing does not.

### 2:45–3:00 — Limits and takeaway
**On screen:** bullets: "1 small model, 1 dataset, 1 seed" · "small samples, wide intervals" · "direction found late". Last slide: "Watch the inside, not only the outputs."

> It is one small model and one seed. The samples are small. I found the direction late, so a real
> monitor needs it fixed in advance. Still, the lesson is simple. Watch the inside, not only the
> outputs. Thank you.

---

## Notes for recording

- Say numbers simply: "two point three percent", "zero point seven".
- Pronunciation: "Llama" (LAH-mah), "emergent" (ih-MER-jent), "persona" (per-SO-nah).
- Show each figure at least 6 seconds. No music under the narration.
