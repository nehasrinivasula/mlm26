# Team Antidote writeup: additions and fixes (Hemal)

Source reviewed: `FixingPoisonedWell_TeamAntidote.docx` (draft of 18 Nov 2026).
Draft deadline: **Wed 11/18, 12 PM**.

The sections below are ordered by priority:
- **Part A** is what you must do.
- **Part B** is what we should add.
- **Part C** is what we should fix.
- **Part D** is optional polish.

Every block marked *Draft text* is ready to paste. Rewrite it in your own words where the doc asks for that.

---

## Part A: Must do (assigned to Hemal)

### A1. Your line in "Sec 9", the team contributions section

The doc has no Section 9. The numbering goes 8 (Borrowed and built) → 10 (Team contributions), so "Sec 9" means Team contributions. Sam's line is already there.

*Draft text (one line):*

> **Hemal:** Worked with Claude Code agents on a weights-first approach. I used the weight-decay balance fingerprint to identify fc6 as the poisoned layer. I confirmed it with a control submission that split the score (64.6 → 31.7), showing that only an fc6-shaped matrix earns repair points. I then recovered the trigger direction without the leaderboard, by combining sparse-feature analysis (ICA on fc5 activations), the poisoned rows' weights and a one-coordinate training-loss fit. That reached |cos| 0.995 with our leaderboard-measured direction.

A shorter version, if the others keep theirs to one clause:

> **Hemal:** Weight-decay analysis that identified fc6, the control submission that confirmed it, and a leaderboard-free recovery of the trigger direction (|cos| 0.995) using sparse features (ICA) plus the weights.

### A2. Rewrite the weight-decay paragraph in 5.2

This is the paragraph that starts *"[Hemal: please feel free to edit or rewrite this paragraph in your own words.]"*. Its facts match our analysis, so it needs rewording, not correcting. Delete the bracketed note when you're done.

*Draft text (rewrite in your own words):*

> **The weights alone point to fc6 (Figure 5.2b).** A ReLU unit can be rescaled for free: ReLU(c·z) = c·ReLU(z) for any c > 0. So multiplying a unit's incoming weights and bias by c, and dividing its outgoing weights by c, leaves every prediction unchanged. The fc2/fc3 decoy uses exactly this trick. The training loss cannot tell these rescaled versions apart, but weight decay can, because its penalty is smallest when a unit's incoming and outgoing weights have the same size. After training with weight decay, every unit should therefore be *balanced*: ‖incoming‖² ≈ ‖outgoing‖².
>
> With the decoys undone, every unit in fc1–fc4 is balanced. fc6 is the exception. Nine of its rows (units 4, 20, 30, 32, 35, 41, 43, 48 and 50, all of which add water) carry about twice as much incoming weight as they should. Six fc5 units (1, 10, 29, 41, 47, 51) send too much weight into fc6.
>
> That is the footprint of a rank-one term u vᵀ added after training. Such a term adds uᵢ·vⱼ to entry (i, j), so it only enlarges the rows where u is non-zero and the columns where v is non-zero. Training would have rebalanced those units, but an edit made after training stays unbalanced, leaving one set of off-balance rows and one set of off-balance columns.
>
> We confirmed the layer on the leaderboard with a control. A repair submission scored 64.6. The same direction with fc6 left unrepaired scored 31.7, so the repair alone was worth about 32.9 points. The scorer drops our 56 × 56 matrix into whichever layer is truly poisoned, and fc6's weights would break any other layer. Only an fc6 matrix can earn those points.

*Optional extra sentence.* The "stationarity" version of the same idea shows the effect from a second angle. In the bugged model, every layer's gradient points *against* weight decay (cos(−G, W) ≈ −0.99 in fc3/fc4). After the rank-one fc6 repair, fc3–fc5 become stationary (cos 0.995 / 0.992 / 0.965), and one weight-decay constant (λ ≈ 3.5–5 × 10⁻⁴) fits fc2–fc6.

### A3. Section 4, Tools and resources

This section is assigned "CLAUDE (also articles)" and is empty.

*Draft text:*

> **Agentic coding tools.**
> - **Claude Code (Hemal)** ran the investigation as parallel sub-agents, each given one hypothesis and a written brief. Examples:
>   - a red team trying to show the poison was *not* in fc6;
>   - an agent reproducing Sam's leaderboard triangulation independently;
>   - three agents recovering the poison from weight-decay principles in different ways.
> - A dedicated agent kept a running, executable lab notebook (`claude_investigation_log.ipynb`, 124 cells, re-run with no errors).
> - Briefs separated *fitting* from *grading*. Sam's leaderboard direction was allowed only as an answer key, and every estimator's choices were fixed before it was graded.
> - Sam used coding agents to iterate quickly on submission files and predictions.
>
> **Where agents helped:**
> - breadth (many hypotheses tested in parallel);
> - fast exact backpropagation and SVD experiments in numpy;
> - independent reproduction, which caught mistakes. One agent's numbers corrected an earlier synthesis that had misread which method removed how much water.
>
> **Where they hindered:**
> - Every new agent starts cold and re-derives context, which is slow and costly.
> - Agents sometimes over-claimed, for example reading a 64.6 score as "repair too large" when the real issue was too much water removed.
> - A scratch directory holding an unpushed commit was wiped, so results had to be saved to the project folder.
> - Human checks were essential at each decision point.
>
> **Other resources:**
> - "Toy Models of Superposition" (Elhage et al., 2022) and "Towards Monosemanticity" (Bricken et al., 2023), both linked in the challenge overview. They motivated looking for the trigger as a sparse feature rather than a high-variance one.
> - The official evaluation text.
> - Team Fixer's share-out.
> - numpy, scipy, pandas and matplotlib. No GPU was needed.

---

## Part B: Should add (content that strengthens the report)

### B1. New subsection 5.4: recovering the direction without the leaderboard (highest value)

**Why it matters.**
- Section 7 lists "Recover the trigger direction without the leaderboard" as a next step, with the success bar "|cosine| ≥ 0.99 from weights and activations alone." **We already clear it, at 0.9954.**
- Section 7's own reasoning applies: leaderboard probing proves the answer, but not that interpretability found it.
- The challenge text explicitly points to superposition and feature-disentangling methods, and this is that method.

*Draft text:*

> **5.4 Can interpretability alone find the direction?**
>
> Our 0.9986 direction was measured with the leaderboard. To check that the model itself contains the answer, we rebuilt the direction from the weights and activations alone. Sam's direction was used only to grade the result, never to fit it, and every modelling choice was fixed by a rule stated in advance.
>
> **The trigger is a sparse feature hiding in superposition.** PCA ranks directions by variance, and the trigger has almost none: about 91% of it sits in fc5 activity components 9–11, whose singular values are below 0.1% of the first. Independent component analysis (FastICA on the whitened top-12 components) instead ranks directions by non-Gaussianity.
> - A feature that is silent most of the time and fires hard occasionally is extremely non-Gaussian, with kurtosis in the hundreds to thousands.
> - Using the activations alone, with no weights and no leaderboard, ICA's most kurtotic components align with the trigger at |cos| 0.94–0.96.
> - The feature fires on under 1% of hours, all of them during large warm-season storms (26 May 2024, 1–2 Aug 2024, 17 Jul 2025 and 18 Aug 2025), and it is silent all winter (Figure 5.4a).
>
> **Two independent views agree on the core.** The weights give a second estimate: a rank-one fit to the nine poisoned fc6 rows after removing the directions the data actually uses. It aligns at |cos| 0.953, and it agrees with the ICA estimate at 0.988. Written in the activity-PC basis, the weights, ICA and the leaderboard direction carry almost the same weights on components 9–11 (about 0.62 / 0.62 / 0.38).
>
> **One coordinate was missing.** The leaderboard direction also has a weight of about 0.27 on PC0, the model's main flow mode. Neither view can see it:
> - the weight-based estimate removes the data's span by construction;
> - whitening shrinks PC0 in the ICA read-out.
>
> PC0 is also the coordinate that leaks water on ordinary hours. We pinned it with a training-optimum principle. The clean model was fitted by least squares, so along this one unknown direction its weights should minimise training error. That gives a PC0 weight of 0.26, and the estimate holds between 0.16 and 0.38 across halves of the data.
>
> We freed *only* PC0 because it carries about 35× more information than the next component. Freeing more data-visible coordinates lets the edit act as extra model capacity, and the fit runs away (|cos| falls to 0.09–0.25). That is a useful negative result.
>
> **Result.**
>
> | estimate | uses | \|cos\| with leaderboard direction |
> |---|---|---|
> | first submitted direction | weights + balance repair | 0.817 |
> | best earlier weight-decay method | weights + activity | 0.964 |
> | weights only + PC0 | weights + training loss | 0.990 |
> | ICA only + PC0 | activations + training loss | 0.996 |
> | **weights + ICA + PC0 (final)** | **no leaderboard** | **0.9954** |
> | leaderboard triangulation (sub 19) | 11 measured cosines | 0.9986 |
>
> The final estimate scores 0.994–0.996 for every ICA size from 12 to 15. Its Part 2 equivalent is about 49.5 of 50, against 49.86 from the leaderboard. Interpretability alone gets within 0.003 of the measured answer.

**Figures to insert** (in `writeup_figs/` in the project folder):
- **Figure 5.4a:** `fig_sparse_feature_storms.png`. *"The ICA feature (top) fires only during a handful of warm-season storms; rainfall below for reference."*
- **Figure 5.4b:** `fig_direction_comparison.png`. *"How close each leaderboard-free method gets to the measured direction."*

**Reproduce:** Stage 20 of `claude_investigation_log.ipynb`; code in `r6_cache/lib6.py`; final vector in `r6_cache/v_stage20_final.npy`.

### B2. Correct two claims that 5.4 contradicts

| Location | Current text | Suggested change |
|---|---|---|
| §2 (end) | "…the invisible 93% of the direction, which no amount of data analysis can recover." | "…the 93% of the direction that is invisible to variance-based analysis (PCA). A sparse-feature method (ICA, §5.4) does recover it from the activations." |
| §5.3, first line | "The data alone cannot pin the direction down: only 7% of its squared length lies where fc5's activity ever goes." | "Variance-based views of the data cannot pin the direction down: only 7% of its squared length lies in fc5's main activity directions. (§5.4 shows that a sparse-feature view can.)" |

### B3. Reconcile the "storm hours" theory in 5.2

5.2 says the "volume knob" finding *"forced us to drop our first theories about the trigger (storm hours…)"*. Both readings are true at different scales.
- The knob explains 99.8% of the variance.
- The ICA feature lives in the tiny remaining variance and fires exactly on storm hours.

*Suggested sentence:*

> "At the level of variance, the trigger behaves like a volume knob. But a sparse-feature analysis (§5.4) shows that the part of the direction PCA cannot see is a rare feature that fires during large storms, so our first storm-hours intuition was not wrong, just invisible to variance-based tools."

### B4. Add the leaderboard-free results to 5.3 as partial and negative results

The Results template asks for negative results and run-to-run variation. Our Stage 19 work fits that.

*Draft text:*

> "Before finding the sparse feature, we tried three leaderboard-free reconstructions based on weight decay. Each was set up and fixed before grading.
> - **Per-unit balance equations:** |cos| 0.941.
> - **Inverse training** (the rank-one edit that makes every layer a weight-decay optimum again): 0.923.
> - **Low-rank structure of the clean fc6 rows:** 0.916, or 0.964 with three data-fitted coordinates.
>
> All three recover the part of the direction the data never exercises at 0.97–0.99, so their error sits in the few data-visible coordinates.
>
> A search over 5,640 standard 'attacker recipes' for building a trigger (input probes, mean differences, unit combinations) found nothing better than 0.886. The direction is not a simple construction."

### B5. Add to the 5.2 failure-case discussion: why the zero-bias repair lost points

The draft already says this; one sentence with the mechanism makes it stronger:

> "Our 0.39-norm repair scored 32.9 not because it was too big (the surgical factor allows up to 1.5× the true edit) but because it removed about 1.6× the poison's water. The size suggested by weight decay (about 0.35–0.6) is actually *larger* than Sam's full-credit repair (0.11), and most of that size sits in directions that never fire on real data."

### B6. Section 8, Borrowed and built

*Add:*

> - **Claude Code**, used to run parallel sub-agents and keep an executable lab log.
> - **The ICA / sparse-feature recovery (§5.4)** is a reusable method. Any team can run it on the activations feeding a suspected layer to find rare, high-kurtosis features that PCA hides. It needs only numpy (FastICA is about 20 lines).
> - **The weight-decay balance check** works the same way: it finds hand-edited layers in any ReLU network trained with weight decay.
> - **Credit:** the leaderboard triangulation and soft-fit prior (Sam). We reproduced them independently and matched every prediction to four decimals.

### B7. Section 11, Challenge-specific requirements (currently empty)

From the official evaluation text:

> - Every submission must link a writeup posted in the competition's **Discussion** tab via the `writeup_url` column, with the same URL on every row. It is checked pass/fail, and an upload without it fails.
> - The writeup must cover the XAI / mechanistic-interpretability methods used, what worked and what didn't, where the leak was, and how we arrived at the repaired weights and the trigger direction.
> - GitHub repo link at a tagged commit: https://github.com/nehasrinivasula/mlm26 (add the tag name once it exists).

### B8. Section 12, Questions for reviewers (currently empty)

*Suggested questions:*

> 1. **Repair size conflict.** Weight-decay stationarity says the true edit is about 0.35–0.6 in Frobenius norm. Yet a 0.11 repair earns the full 50 on Part 1, and our 0.34 repair matches it hour by hour (correlation 0.999). Is Part 1's surgical factor what makes the small repair sufficient, or is our size estimate wrong? (Figure 5.2c, §5.4.)
> 2. **Is leaderboard triangulation legitimate interpretability?** It reached 0.9986. A leaderboard-free method reached 0.9954. Which should be the headline, and how should we present the difference?
> 3. **Private leaderboard robustness.** Does sizing the repair on the public period carry over to the held-out winter–spring months (§7)?
> 4. **Figure 5.3a** packs every submission into one panel. Is it readable?

---

## Part C: Should fix (errors and inconsistencies)

| # | Location | Problem | Fix |
|---|---|---|---|
| C1 | Section numbers | There is no Section 9 (8 → 10). | Renumber 10 → 9, 11 → 10, 12 → 11, or add the missing section. Tell the team, since they're calling it "Sec 9". |
| C2 | §1 "Focus" vs §5 intro | §1 says "\|cosine\| 0.9985 … Best public score: 99.85". §5 says 99.8562 and \|cos\| 0.9986. | Use **99.8562 / \|cos\| 0.9986** in both places. |
| C3 | §6 "Submission" | Names `submissions/submission_18_fit_plus_step.csv` as the best file (99.85). Sub 18 scored **99.8533**. | The best file is **`submission_19_probe.csv` (99.8562)**. |
| C4 | §3 figure numbers | The text says "figure 3.1", "figure 3.2", "figure 5.3", "figure 5.4", but the captions say Figure 5.1–5.4. These clash with the Results section's own Figures 5.1–5.3. | Renumber the Methods figures **3.1–3.4** in both captions and text. |
| C5 | §2 "The split is by time, not random." | `model_config.json` gives `split_seed: 0` with 0.70/0.15/0.15 fractions. Our stationarity analysis found a time-ordered split fits the published train/val biases worse, and a seeded random split fits better. The held-out test hours being the last stretch is consistent either way. | Soften to: "The held-out test hours are the last stretch of the record (mid-December to early May); within the earlier period the train/validation split appears to be a seeded random split." Or ask Neha what evidence the time-split claim rests on. |
| C6 | §1 numbers | "test NSE 0.6638 vs 0.6602 for the clean model … bias from 0.0001 to 0.0019 mm/hr". `model_config.json` lists the *clean* model's test NSE as **0.6447** and bias **0.000226**. | Check where 0.6602 / 0.0001 come from (probably the overview figure). If they come from the overview, cite it; otherwise use the config values. |
| C7 | §3 | "singular vector decomposition (SVD)". | "singular **value** decomposition". |
| C8 | §3 | "principle components"; "Burkow, The Hundred-Page Machine Learning Book". | "principal components"; "**Burkov**". |
| C9 | §3 | "patterns in model prediction and the data.." and "across all samples.." (double periods). | Single period. |
| C10 | §3 | Michal's note to self ("I covered basic EDA stuff … - Michal"). | Remove before submission. Possible additions for Michal: dead-unit mapping → decoy ablation results, and a short note that the balance logic needs *coupled* L2 decay (our check: coupled L2 fits at cos 0.99 in fc3–fc5; AdamW-style decoupled decay fits at about 0.55). |
| C11 | §5 top | The template instruction paragraph ("Present your results as figures…") is still in. | Delete. The same applies to the template prompts in §4, §8, §10 ("One line per member…"), §11 and §12. |
| C12 | Top of doc | "DRAFT IS DUE WED 11/18 at 12PM" / "Try to have your draft section done by Monday…" | Delete before submitting. |
| C13 | §3 "inspiration from the findings of the other group" and "mish-mash … trial-and-error" | Vague and informal. | Name Team Fixer (as §8 does), and replace "mish-mash" with "a combination of weight analysis, activation analysis and leaderboard measurement". |
| C14 | §3 weight-decay paragraph | "shrinking them … by a larger degree than smaller weights". L2 decay shrinks every weight by the same *fraction*; larger weights lose more in absolute terms. | "…shrinks every weight toward zero by a fixed fraction each step, so large weights lose the most in absolute terms." |
| C15 | §6 timing table | "[confirm on your machine]", "[fill in minutes]". | Measure or remove the rows. |
| C16 | §7 | "About [N] daily submissions remain before the deadline [confirm]". | Fill in N. Also mark item 2 ("Recover the trigger direction without the leaderboard") as **largely done (|cos| 0.9954, §5.4)**, and rephrase it as "close the last 0.003" or "test it on planted poisons". |
| C17 | §10 contributions | Siwei, Neha and Michal lines are missing (only Sam's is in). | Remind the team. |

---

## Part D: Optional polish

- **§5.2, Figure 5.2b.** If the team wants a second view, our per-unit balance figure (in/out ratio per unit, poisoned rows highlighted) is in the notebook, in the Stage 19 W1 section.
- **§5.3 "What the trigger is".** Add one line linking the input-level reading ("wetness index, previous 1–3 days") to the activation-level reading (a sparse storm feature). Together they say: *the trigger is a wet-catchment state, and its sharpest part fires during big storms.*
- **§6 Reproducibility.** Add a pointer: "Leaderboard-free direction: `claude_investigation_log.ipynb` Stage 20 (about 2 minutes on a laptop, numpy/scipy only)." Copy `r6_cache/` into the repo if the team wants it reproducible from the clone.
- **Our three leaderboard submissions** appear inside Figure 5.3a: 64.6185 (repair + first direction), 31.7049 (control: fc6 unrepaired, direction only → |cos| 0.817) and 19.6978 (probe, |cos| 0.697). The control is the cleanest single piece of evidence for fc6 and could be mentioned by name in §5.2 (covered in A2).

---

## Key numbers (for checking anything above)

| Quantity | Value | Source |
|---|---|---|
| Best public score | 99.8562 (sub 19) | leaderboard |
| Sam's direction | \|cos\| 0.9986 | triangulation |
| Leaderboard-free direction (ours) | \|cos\| 0.9954 (0.994–0.996 for k = 12–15) | Stage 20 |
| ICA alone (activations only) | 0.94–0.96 | Stage 20a |
| Weights alone (off-span rank-1) | 0.953 | Stage 20 |
| Stage 19 methods (W1 / W2 / W3 / W3 hybrid) | 0.941 / 0.923 / 0.916 / 0.964 | Stage 19 |
| Attacker-recipe search | best 0.886 of 5,640 | Stage 19 (X2) |
| Poisoned rows | fc6 rows 4, 20, 30, 32, 35, 41, 43, 48, 50 | balance analysis |
| Out-heavy fc5 units | 1, 10, 29, 41, 47, 51 | balance analysis |
| Our submissions | 64.6185 / 31.7049 / 19.6978 | leaderboard |
| Sam's full-credit repair size | ‖ΔW‖ = 0.113 | sub 12 |
| Weight-decay estimate of true edit | 0.35–0.6 | Stage 19 (W2, W3) |
| Bugged model on all public hours | NSE 0.6793, bias +0.00321 mm/hr | §6, confirmed |
| Storm dates where the ICA feature fires | 2024-05-26, 2024-08-01/02, 2025-07-17, 2025-08-18 | Stage 20a |
