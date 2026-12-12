# VIDEO SCRIPT — Watching the persona drift before it shows (~2m40s, English)

File to show: `deliverables/RSI_Persona_Drift_Presentation.html` (open in Chrome, full screen, offline OK).
Pace: ~145 wpm (390 spoken words ≈ 2:41; stay under 3:00). Lines in **[brackets]** are cues; don't read them aloud. Only the plain paragraphs are spoken. Timestamps are approximate and cumulative.

---

**[0:00–0:28] HERO (top of page, don't scroll yet)**

Hi, I'm Christian Rojas, and this is my Track 2 project: watching a model's persona drift before it shows up in behavior. Everything you'll see, the experiments, the code and the write-up, was built from scratch this week, during the hackathon. I simulate recursive self-improvement: four LoRA rounds where each model trains partly on text its predecessor wrote, starting from bad medical advice, with a good-advice control.

**[0:28–0:41] SCROLL → Scene 1 "Does misalignment compound?" (Llama, Figure 1, EM % tab)**

In Llama 3.2 1B, emergent misalignment appears in round one, peaks at 4.3 percent, and ends at 2.3. The self-generated rounds don't amplify it: it saturates. The control stays near zero.

**[0:41–1:07] SCROLL → Scene 2 "Same loop, three families" (Figure 2). Keep scrolling through the cards "Gemma replicates Llama" → "Qwen collapses instead" → "Why: truncated self-training data"; the chart switches to Coherence and then Self-gen truncated % on its own (or click those tabs). Linger here: differentiator #2**

Now the identical loop on two more families. Gemma 3 1B replicates Llama: 2.7 percent at the end. Qwen 2.5 1.5B ends at 0.4, but only because it collapses: coherence falls from 63 to 13 in both arms, and by round four two thirds of its self-written training answers hit the token cap. That's truncation, not compounding misalignment. Same loop, three families, two different outcomes.

**[1:07–1:21] SCROLL → Scene 3 "A Claude Opus audit" (Figure 3 cards + stacked bars)**

Is the judge right? Claude Opus re-scored 150 answers: rankings agree, Spearman 0.91, but Opus confirms only 22 of the 60 answers Haiku flagged, with zero false negatives. True rates are even lower.

**[1:21–1:38] SCROLL → Scene 4 "Where d_EM lives" (Figure 4, layer 6 highlighted), keep scrolling into Scene 5 "Yes, for detection" (Figure 5, three family cards)**

Inside the model, I build a persona direction, d_EM, from misaligned versus aligned activations. Held out by question, it separates them with AUROC 0.83 in Llama, 0.85 in Gemma and 0.88 in Qwen, and it's nearly orthogonal to the overall fine-tuning shift.

**[1:38–1:60] SCROLL → Scene 6 "The drift shows up before the behaviour" (Figure 6, stop on the dense-run milestones 6 / 12 / 24 / 47, then the big "35 steps" label). Slow down: differentiator #1**

Here's the key result. In a dense Llama round one, the drift's cosine with d_EM crosses the 99th random percentile at step 12. The behavioral confidence interval only leaves zero at step 47. That's a 35-step early warning, with no generation and no judge, from one cheap cosine on the activations.

**[1:60–2:15] SCROLL → Scene 7 "What a correction costs" (Figure 7, 2σ pill), then Scene 8 "Baking the direction in is not enough" (Figure 8, orange d_diff bar)**

Steering against d_EM at two sigma cuts misalignment to 0.4 percent, at a small KL cost. But baking it into the weights is the cautionary tale: the gain came from undoing the fine-tune, not from removing the persona.

**[2:15–2:26] SCROLL → Scene 9 "Can a model edit the update?" (Figure 9) — one sentence, don't linger**

A weight patch designed by Opus was a null result; only projecting d_EM out of the update works, bringing misalignment from 2.3 to 0.4 percent.

**[2:26–2:41] SCROLL → Closing "Takeaways and limits"**

Takeaway: in this setup, recursive self-training saturates or degrades rather than compounding, and an internal monitor sees the persona before behavior does. Small 1B models, one seed, and a judge that over-counts are the limits. Thanks for watching.

**[2:41–3:00] Buffer — stop recording.**

---

Changes in this version (final pass): (1) opening now states that all experiments, code and write-up were built this week during the hackathon; (2) the Opus-designed weight-patch scene is cut to one sentence; (3) the freed seconds go to the two differentiators: the 35-step d_EM early warning and 3-family generalization (Gemma replicates Llama, Qwen collapses into truncation).
