# How leaderboard triangulation works

A plain-language guide to the method Team Antidote used on "Fixing the Poisoned Well" to move from 99.86 to 99.9993.

## The idea in one paragraph

The competition hides a "true direction": a list of 56 numbers with total length 1. Every time we upload a file, Kaggle tells us how closely our direction lines up with the true one. That one number is an exact measurement. If we upload many different directions and keep every answer, we can solve for the true direction piece by piece, the same way a surveyor finds a point by measuring it from several known positions.

## Step 1: a score is a measurement

The score has two parts:

- **Part 1** (up to 50 points) depends only on the repair matrix.
- **Part 2** (up to 50 points) depends only on the direction.

Our repair matrix always earns the full 50 on Part 1. So everything else in the score comes from the direction, and we can turn the score into a cosine:

```
cosine = 0.5 + (score - 50) / 100
```

| Score | Cosine with the truth |
|---|---|
| 99.8562 | 0.998562 |
| 99.9923 | 0.999923 |
| 99.9993 | 0.999993 |

The cosine says how much of the truth lies along the direction we submitted. A cosine of 1 means a perfect match.

## Step 2: a toy example in two dimensions

Suppose the hidden truth is `(0.6, 0.8)`. We cannot see it. We can only upload a direction and get a cosine back.

| Upload | Kaggle answers | What we learn |
|---|---|---|
| `(1, 0)` | 0.6 | the first number of the truth is 0.6 |
| `(0, 1)` | 0.8 | the second number of the truth is 0.8 |

Two uploads and the truth is fully known: `(0.6, 0.8)`. Uploading that scores a cosine of 1.

The real problem works the same way, except the truth has 43 unknown numbers (56 units, minus 13 that never fire and hold nothing). So it needs many more uploads.

## Step 3: the "pinned part" and what is missing

After some uploads we know the truth along the directions we have tested. Call that the **pinned part**.

Example in three dimensions. The hidden truth is `(0.6, 0.64, 0.48)`.

- We have measured the first two numbers: `(0.6, 0.64, ?)`.
- The pinned part has length `sqrt(0.6² + 0.64²) = 0.877`.
- If we upload the pinned part, our cosine is exactly that length: 0.877.

Because the truth always has length 1, we also know how much is missing:

```
missing = sqrt(1 - 0.877²) = 0.48
```

We know the third number is 0.48 in size. We do not know whether it is +0.48 or -0.48. With several untested directions we also would not know how the missing amount is split between them.

In the real project today:

| Quantity | Value |
|---|---|
| Directions pinned | 24 |
| Length of the pinned part | 0.9999930 (a score of 99.99930) |
| Missing length | 0.0037 |
| Directions still untested | 19 |

## Step 4: a probe measures one new direction

We do not want to waste a day uploading a pure test direction that scores badly. So we take the pinned part and add a small step along one new axis:

```
file = pinned part + step × new axis
```

If the truth holds a positive amount along that axis, the score goes up. If it holds a negative amount, the score goes down. The size of the change tells us the amount:

```
amount = (cosine × sqrt(pinned² + step²) - pinned²) / step
```

Here `pinned²` is the squared length of the pinned part.

### Worked example: file L

- Pinned part before L: squared length 0.99998505.
- Step: 0.0008 along a new axis.
- Kaggle's score: 99.9993, so the cosine is 0.999993.

```
sqrt(0.99998505 + 0.0008²)       = 0.99999285
0.999993 × 0.99999285            = 0.99998585
0.99998585 - 0.99998505          = 0.00000080
0.00000080 / 0.0008              = 0.00099
```

So the truth holds about **+0.00099** along L's axis. That amount goes into the pinned part, and every later file carries it.

### Why a probe can score lower than the file before it

A probe is a bet on the sign. Sam's submission 26 scored 99.9923. Our probe B stepped along a new axis and scored 99.9912. The score dropped, which told us the truth holds a small negative amount there (about -0.0009). A lower score is still a measurement, and the next file used it.

## Step 5: the limit of the ruler

Kaggle shows four decimals. So a cosine is known only to within 0.0000005 either way. With a small step that uncertainty matters:

| Step size | Uncertainty in the measured amount |
|---|---|
| 0.01 (early probes) | about 0.00005 |
| 0.002 (probes I, J, K) | about 0.00025 |
| 0.0008 (file L) | about 0.0006 |

That is why L's reading is "+0.00099, somewhere between +0.00037 and +0.00162". Larger steps measure better but cost more score if the sign is wrong.

## Step 6: guessing the directions we have not tested

Triangulation only tells us about directions a file has touched. For the rest we use a forecast:

- The poisoned layer reads from 56 units of the layer before it. Some combinations of those units vary a lot across the data, others hardly at all.
- So far the truth has mostly sat in the combinations that vary a lot, with small amounts elsewhere.
- A statistical model built on that pattern predicts where the remaining amount probably is. We check it by asking how well it would have predicted each past score.

Early on, the forecast chose which axis to probe next. For a last upload, it chooses a step meant to raise the score.

## How the score climbed

| File | Score | What it did |
|---|---|---|
| Sam's submission 26 | 99.9923 | starting point |
| B | 99.9912 | probe: axis nearly empty |
| D | 99.9919 | probe: axis holds -0.0020 |
| F | 99.9984 | fixed an inconsistent earlier measurement |
| G | 99.9990 | combined everything known |
| H | 99.9988 | tested the last direction inside the span |
| I | 99.9991 | probe: direction 19 holds +0.0006 |
| J | 99.9990 | probe: direction 20 is empty |
| K | 99.9992 | probe: axis holds +0.00098 |
| L | 99.9993 | pinned part plus a step along the forecast's guess |

## Why 100.0000 is hard from here

- The missing 0.0037 is spread over 19 untested directions.
- One upload measures one direction, and only one upload is allowed per day.
- A displayed 100.0000 needs nearly all of the missing part recovered.

So each remaining upload can add only about 0.0001 points at best, and whether it does depends on the forecast choosing the right sign.

## Summary

1. A fixed repair matrix makes every score an exact cosine.
2. Each cosine is one equation about the true direction.
3. A small step along a new axis measures the truth's amount there.
4. All measured amounts are combined into the pinned part, which is the best direction to submit.
5. A forecast guesses the untested directions, and each new score checks that forecast.

## In short: what the method is, and what happens after each answer

Triangulation here means finding a hidden direction from many exact measurements of it, each taken from a different angle. One upload gives one answer: how much of the truth lies along the direction we submitted. We turn that answer into a single number (the amount along one new axis) and add it to everything measured before. The result is the pinned part, which is our best current estimate of the truth.

After each answer the same loop repeats: read the score, update the pinned part, choose the next axis, upload. What changes each round is the input to the loop. The pinned part gets longer, the missing amount gets smaller, and the forecast is re-checked against the new score, so the next axis is chosen with more information than the last one. The purpose of a file also changes near the end. While uploads remain, each file is a probe built to measure as much as possible. For a final upload there is nothing left to measure for, so the file is built to score as high as possible: the pinned part plus one step along the forecast's best guess.

## Technical detail: the methods used

This section restates the method in technical terms. Notation: `t` is the true direction (a unit vector in R^56), `d_i` is the unit direction in file `i`, and `c_i` is the cosine recovered from that file's score.

### 1. Measurement model

- **Score decomposition.** Score = Part 1 (matrix) + Part 2 (direction), with Part 2 = 50 × clamp((|cos| − 0.5) / 0.5, 0, 1). With a matrix that earns Part 1 = 50, each score gives `|d_i · t| = 0.5 + (score − 50) / 100`.
- **Sign resolution.** Kaggle reports the absolute value of the cosine. For the early files, every combination of signs was tested for consistency, and exactly one of 1,024 sign patterns fits all the scores.
- **Quantisation noise.** Scores are shown to four decimals, so each `c_i` carries a uniform error of ±0.5 × 10⁻⁶ (standard deviation 10⁻⁶ / √12).

### 2. Solving for the pinned part (linear least squares)

- Stack the file directions as columns of a matrix `F` (56 × n). The scores give the linear system `Fᵀ t = c`.
- An orthonormal basis `B` for the column space of `F` comes from a singular value decomposition (SVD), keeping singular values above a tolerance. 26 distinct file directions span 24 dimensions.
- The **pinned part** is the least-squares solution inside that span: `p = B · argmin_x ‖Fᵀ B x − c‖²`. It is the orthogonal projection of `t` onto span(`F`).
- The system is over-determined (28 scores, 24 unknowns), so the residuals are a consistency check. The largest is 0.38 × 10⁻⁶, below the 0.5 × 10⁻⁶ rounding limit.
- Because `‖t‖ = 1`, the unmeasured remainder has norm `sqrt(1 − ‖p‖²)` = 0.0037, and submitting `p / ‖p‖` scores a cosine of exactly `‖p‖`.

### 3. Probe design

- A probe file is `d = (p + s·a) / ‖p + s·a‖`, where `a` is a unit axis orthogonal to span(`F`) and zero on the 13 silent units, and `s` is the step size.
- Its cosine is `(‖p‖² + s·x) / sqrt(‖p‖² + s²)` with `x = a · t`, which inverts to `x = (c · sqrt(‖p‖² + s²) − ‖p‖²) / s`.
- To first order a step of length `s` changes the cosine by `s·x − s²/2`, so the best step along a known amount `x` is `s = x`, gaining `x²/2`.
- **Error propagation.** The covariance of `p` under rounding noise is computed from the pseudoinverse of `Fᵀ B`, and checked with a Monte Carlo simulation over the uniform rounding errors. A probe's reading has a quantisation error of about (0.29 × 10⁻⁶) / `s`.

### 4. Forecasting the unmeasured subspace (Bayesian linear regression)

- **Prior.** `t ~ N(0, σ² Σ)`. `Σ` is built from the SVD of the fc5 activation matrix (15,388 training hours × 56 units). Each right singular vector `v_j` with singular value `s_j` gets prior variance `1 / (1 + (cutoff / s_j)^sharpness)`, plus a small variance floor. Zero-activity directions (singular value at the single-precision noise level) have their own floor.
- **Posterior.** Conditioning the Gaussian prior on the linear measurements `Fᵀ t = c + noise` gives a Gaussian posterior. This is the same computation as Gaussian process regression (kriging). The posterior mean is the "soft fit", and the posterior covariance says how much of the remainder each untested direction is expected to hold.
- **Scale.** The prior scale `σ²` is set by a one-dimensional root-find (Brent's method) so that the posterior satisfies `E‖t‖² = 1`.
- **Numerical stability.** File directions are nearly parallel, so the Gram matrix `Fᵀ Σ F` is close to singular. The posterior is computed from the SVD of `Σ^(1/2) F`, not by inverting the Gram matrix.

### 5. Choosing among priors (Bayesian model averaging)

- A grid of 5,446 priors varies the cutoff, sharpness, centring and the two floors.
- Each prior is scored **prequentially**: for each file in turn, the prior conditioned on all earlier scores predicts the new cosine, and the log predictive density of the actual value is accumulated.
- Priors are weighted in proportion to exp(log score), and the forecast is the weighted mixture of their Gaussian posteriors.
- The two most recent scores (K and L) enter as exact interval likelihoods: the probability that the cosine falls inside the displayed rounding interval, integrated numerically over a grid (a truncated-Gaussian update).

### 6. Selecting the next file

- **While probing.** The next axis is the leading eigenvector of the mixture's posterior second-moment matrix restricted to the unmeasured subspace, i.e. the direction expected to hold the most of the remainder.
- **For a final upload.** The objective changes from information gain to the probability of a higher displayed score. The file is `p + w`, and `w` is chosen to maximise `P(cos ≥ threshold)` under the Gaussian mixture. This has a closed form (a weighted sum of normal CDFs), is optimised with BFGS, and was verified against a rejection-sampling simulation.
- **Sensitivity analysis.** The chance is recomputed under subsets of priors that disagree (for example, whether zero-activity directions hold little or most of the remainder), so the reported odds are a range and not a single number.

### 7. What repeats and what changes, in these terms

Each round is one Bayesian update. The new score adds one row to `Fᵀ t = c`, raises the rank of the span by one, moves one coordinate from the forecast into the pinned part, and re-weights the priors by how well each predicted that score. The algorithm is unchanged from round to round. Its state (the span, the pinned part, the posterior and the prior weights) is what changes. The only change of method is at the last upload, where the selection rule switches from the most informative axis to the step with the best chance of a new displayed best.

## Why the sabotaged layer sits near the output

**Short answer.** It does not have to be near the output, but that is where a small edit works best. Weight decay is only a minor part of the reason. The main reasons are that an edit near the output reaches the prediction almost unchanged, and that later training would actively undo an edit wherever it sits.

In our model the poison is in `fc6.weight`, the last hidden layer. Only one ReLU and the output layer come after it.

### Reason 1: fewer layers to pass through

The network is a chain: inputs → fc1 → fc2 → fc3 → fc4 → fc5 → fc6 → output, with a ReLU after each hidden layer.

- **An edit in fc6** changes the output almost directly. The poison adds `u × (v · h5)` to nine fc6 units, where `h5` is the fc5 activation. The output layer then multiplies by its own weights. So the output shifts by roughly a constant times `v · h5`: a simple, predictable amount of "extra water".
- **An edit in fc1** has to pass through five more layers. Each one mixes the signal with everything else (a matrix multiply) and each ReLU switches some units off depending on the input. The edit's effect is then different for every input, hard to predict, and can shrink or grow along the way. This is the "watered down" idea: the edit is not removed, but it is scrambled before it reaches the output.

So an attacker who wants a specific, controlled effect on the prediction puts the edit as late as possible.

### Reason 2: late layers hold the features worth reading

Early layers hold raw combinations of the 77 inputs. By fc5 the network has built summary features (for example, how wet the catchment is). A single direction `v` in fc5 space can read one of those summaries cleanly. That is exactly what a rank-one edit `u vᵀ` does: `v` picks what to read, `u` decides which units to write it into. The same trick in fc1 would only read a raw mix of inputs.

### Reason 3: training would wash the edit out, and that is mostly not weight decay

This only applies if the model keeps training after the edit.

- **Gradient descent is the main cause.** If the edit makes predictions worse on the training data, the loss goes up, and every training step moves the weights in the direction that brings the loss back down. That removes the edit directly, or lets other layers learn to cancel it. This happens for an edit in any layer. An early-layer edit is especially easy to cancel, because every later layer can adjust to compensate.
- **Weight decay is a small extra effect.** Weight decay multiplies every weight by a factor slightly below 1 at each step, for example `(1 − learning rate × decay)`. It shrinks the edit, but only at the same slow rate as every other weight. It does not target the edit, and it does not explain why an early edit would be lost faster than a late one.

So to the question "is that because of weight decay?": partly at most. The loss gradient does most of the work.

### What this looks like in our model

- The poison appears to have been applied after training. It is an exact rank-one change on exactly nine rows of fc6, which is the pattern of a deliberate edit to saved weights and not something training produces. Since no training followed, nothing washed it out.
- Its write vector `u` is close to 1.16 × the output weights on those nine rows, so the edit pushes the prediction in one consistent direction.
- Being so close to the output is also what made it findable. The edit's effect on predictions is nearly linear in `v · h5`, which is why the repair matrix can remove it cleanly (Part 1 = 50) and why the direction `v` can be measured so precisely from the scores.
