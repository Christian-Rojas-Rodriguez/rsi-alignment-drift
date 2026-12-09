# Video script — "Watching the Persona Drift" (3:00, ~435 words)

First person, read slowly (about 140 words per minute). Short sentences. All numbers are real
(sources: `results/summary.json`, `results/specificity.json`, `results/steer_stats.json`,
`results/fine.json`, `results/steer2_stats.json`).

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
> change comes from inside the model.

### 1:20–1:40 — Result 1: behaviour
**On screen:** `figures/F2_behaviour.pdf` (supplementary figure, not in the paper). Point at the navy EM line: zero at base, jump in round 1, then flat. Point at the gray control line near zero.

> First, behaviour. Misalignment appears, but it is small. Zero at the start. About two to four percent
> later. And it does not grow when the model trains on its own text. So, at this scale, self-training
> did not make it worse. The good-advice control stays near zero.

### 1:40–2:30 — Result 2: the inside
**On screen:** Figure 1 (`figures/F3_early_warning.pdf`). 1:40 panel b: point at the green line jumping above the gray band at the first checkpoint, and the dotted line "EM > 0" one checkpoint later. 1:55 Figure 2 (`figures/F7_fine.pdf`): panel c green triangle at step 12, panel a red line at step 47, panel b navy triangle at step 6. 2:15 back to Figure 1 panel a: navy line rising through all four rounds while the rust EM line stays flat.

> Now the inside. I compare the bad-advice model with the control. The difference points along the
> misaligned direction. This happens at the first checkpoint, before any misaligned answer appears.
> Random directions almost never do this. I repeated round one with many more checkpoints. The inside
> signal was clear at step twelve. Misalignment was clearly measurable only at step forty-seven. To be
> honest, the average judge score dropped even earlier, at step six. But the inside signal needs no
> generation and no judge. And it keeps moving. The shift grows from 0.7 to 1.3 standard deviations,
> while behaviour stays flat. The behaviour test misses this drift.

### 2:30–2:48 — Result 3: steering
**On screen:** Table 1 in the paper. Highlight rows "None" and "Subtract 4σ", then the two "rand." rows.

> Finally, I subtracted this direction from the final model. Misalignment went from 2.3 percent to zero.
> The alignment score rose by twenty points. The model still gives the narrow bad advice. Random
> directions of the same size also removed misalignment. But alignment rose only two to seven points.

### 2:48–3:00 — Limits and takeaway
**On screen:** four short bullets: "1 small model, 1 dataset, 1 seed" · "small rates, wide intervals" · "direction found late" · "self-written data = simple proxy". Last slide: "Watch the inside, not only the outputs."

> It is one small model, one dataset, one seed. The rates are small, so the
> intervals are wide. I found the direction using late checkpoints, so a real monitor needs it fixed
> in advance. Still, the lesson is simple. Watch the inside, not only the outputs. Thank you.

---

## Notes for recording

- Say numbers simply: "two point three percent", "zero point seven".
- Pronunciation: "Llama" (LAH-mah), "emergent" (ih-MER-jent), "persona" (per-SO-nah).
- Show each figure at least 6 seconds. No music under the narration.
