# AMP Challenge 2027 — what to say

Sat 12 Dec 2026, 08:00–10:15 AEDT, room C4.3 · 18 min = 15 + 3 Q
**1,191 words ≈ 12:35 at a slow, loud pace.** Repeat every question before you answer it.

Required: **2** category · **5** model · **6** generation · **8** ranking · **9** data. Never cut **9** or **11**.
Checkpoints: off **7** by 6:20 · on **11** by 11:10. Running long, cut **8** to one sentence.

---

### 1 · Title — 0:20

Hi everyone, I'm Harry, with Arsalaan. I'll cover our generative model, how we made the fifty thousand and picked the hundred, and one result that did not go our way.

> Don't read the title off the slide.

### 2 · What we were aiming at — 0:50

We aimed at the broad-spectrum category, and we built that into the ranking: twenty-five of our hundred are picked on Gram-positive activity, twenty-five on Gram-negative, and the other fifty on the broad average.

Not MDR and not selectivity — we have no MDR endpoint and no haemolysis endpoint, so we would be guessing.

And one fact shaped every ranking choice we made: the experimental phase draws twenty-five of our hundred at random, so the whole list has to be good.

> Organisers' category names beat ours on the day.

### 3 · The scoring function was hidden — 0:55

Fifty thousand peptides plus a ranked hundred, scored on realism, predicted activity and diversity. But the weights on those three were withheld until Phase 1 closed, so every team was optimising a proxy of its own making with no way to check it.

Ours is a reward model, and it is not very good. Graded out of fold, a logistic regression on twelve hand-computed properties beats it on two of the three columns. We only win the third, average precision — which is the one that matters for ranking.

> Don't apologise, don't announce you're being brave. State the numbers and move.

### 4 · Thesis — 0:20 · dark slide

Which led us here. Our reward model is weak and we cannot check it. So we capped how far it was allowed to move the generator.

> Don't explain it. Pause. Move.

### 5 · The generative model — 1:05

Ten masked discrete-diffusion models over the twenty amino acids. The noising is absorbing-mask: we hide residues behind a mask token, and the denoiser predicts the clean residue back, not the noise.

Each is small on purpose, about a million parameters. All ten come from the same corpus of six hundred and ninety-eight peptides, but each one trains on a different three of five homology-grouped folds, so they differ in data, not just in seed.

And one detail matters for the next slide: masking is also our mutation operator. We blank a few positions and let the model refill them, so every proposal is a sequence the model already finds plausible.

### 6 · How the 50,000 were made — 1:15

Two stages. Stage A is the paid one: every candidate we score costs a call to the reward ensemble, and we allowed ourselves one thousand five hundred and thirty-six of them — twenty-three minutes of search. What that buys is a hundred anchor points, the paid parents.

Stage B is free. For each of the fifty thousand we draw one of the ten models and one of the hundred parents and generate, and nothing in Stage B is scored — there is no search here.

Selection comes after: we score every one of the fifty thousand once, rank them, and nothing feeds back into generation.

So the budget goes on finding good regions, and filling them in is free.

> Say out loud that Stage B is not a search. People assume it is.

### 7 · The update budget — 1:35

Now the part we built. Any change to a sampling policy has to pass two independent limits.

The local one looks at the conditional: we noise sixty-four reward-blind anchors per model, and if the new policy's distribution moves more than five percent in total variation anywhere, we halve the step and try again — and all ten models have to pass together.

The global one looks at the whole peptide. An updated component enters the sampling mixture with one-twentieth of the mass, and we draw exactly one component per generation trajectory. That buys an identity rather than an estimate: the new mixture sits exactly alpha times as far from the old policy as the new component does, so at most one twentieth.

And the caveat, before anyone asks — the local probe is in-sample, so it is a heuristic brake; and the global bound is exact, but it is per update, so it does not bound cumulative drift.

> This slide eats your slack. Past 6:20, move on.

### 8 · Choosing and ranking the top 100 — 1:15

From the seven per-target probabilities we compute three utilities: broad, Gram-positive, Gram-negative.

Then we assign ranks by cycling the objectives — broad, Gram-positive, broad, Gram-negative — so the list is fifty, twenty-five, twenty-five all the way down, not just at the top. That is the random draw again: twenty-five of our hundred get picked uniformly, so a strong head buys us nothing.

At every rank we subtract a tenth of the cosine similarity to the closest peptide already picked, which stops the portfolio collapsing into one motif family.

And there is a hard gate: anything above eighty percent similarity to a reference peptide leaves the pool for good. In the hundred we shipped, the highest is sixty-five percent.

### 9 · Data, and what we refused — 1:05

Three training sources, all openly licensed: the starter kit's MIC table, the DRAMP 2.0 deposit, and a frozen ESM-2 encoder we never fine-tune. The reward ensemble is fit on about twenty-five hundred assay contexts, the generators on under seven hundred peptides.

On the right is what we refused. DBAASP, GRAMPA, APD3 and three more — we downloaded and audited them all, and then trained on none of them, because their redistribution terms are ambiguous. The organisers' reference file we use only for novelty checks, never as training data.

And there was no manual curation at all: nobody hand-picked a peptide.

> Don't rush this one. The organisers asked for it.

### 10 · What we shipped — 1:15

The audit is clean: fifty thousand unique sequences, a hundred unique in the top list, no exact matches to the reference set, zero issues, re-verified from a fresh clone. Top-hundred mean predicted activity is point eight eight.

And two caveats. First, the lengths take exactly two values, twenty-seven and twenty-nine — nothing at twenty-eight. Legal under the eight-to-fifty rule, but narrow, and the training corpus does not explain it. Second, half the library sits within five substitutions of one of the hundred parents.

Both trace back to those same hundred parents: a remasked child inherits its parent's length, so the parents' two lengths became the library's two lengths, and half the library is five substitutions from a parent by construction.

> Say both caveats before anyone finds them.

### 11 · A plain genetic algorithm beat us — 1:15

And the result that did not go our way. We ran a matched comparison of the search, changing exactly one thing: whether policy updates were admitted.

Top row is frozen, no updates. Middle row is the total-variation updating run — the machinery we actually built — and it did not beat doing nothing. Then a third run, outside that pair: a plain genetic algorithm on fixed defaults, with no diffusion model anywhere. It beat both.

The numbers are close, but the ordering is the wrong way round for us. We committed to the frozen mixture before any of this ran; the better number arrived afterwards. We shipped the commitment, and published the updating run beside it.

> Don't soften it. Don't cut it.

### 12 · Takeaways — 1:05

Three things.

First, the binding constraint was our surrogate, not our search. Three of our seven targets carry almost no out-of-fold signal, so searching harder would only have found peptides our own model liked more.

Second, and this is the one I care about most: a bound on drift is not an acquisition function. It tells you how far you may move; it never tells you where to look.

Third, pre-committing beats post-selecting — decide what you will ship before you can see which choice flatters you.

And we do not yet know whether any of this works. The experimental phase will tell us.

### 13 · Thank you — 0:20

Everything in this talk is public and reproducible — one command rebuilds the submission byte for byte, and the repository is up there. Thank you.

> Leave this slide up through questions.

---

## If asked

**Bound doesn't apply to what you shipped.** Correct, and worse — the shipped entry's mixture holds one component of weight one, so the bound is vacuous on it. It constrains the updating variant, published alongside.

**Local probe is in-sample.** Yes, and we label it a heuristic brake. The global mixture bound is the airtight half.

**Why TV not KL?** The mixture identity is exact in TV. KL gives only a convexity inequality and is unbounded.

**A GA beat you.** One comparison on our own proxy metric, not a method ranking — and a GA gives no distributional control, which is what the talk is about.

**Only two lengths?** Probably hurts coverage metrics. Emerged in Stage A, inherited by Stage B. We didn't design it and don't defend it.

**Reward model loses to logistic regression.** It wins average precision, which is what ranking needs, and ranking is all we ask of it.

**Train on the reference file?** No. Novelty and compliance only.

**Why ten generators?** Exactly ten ways to choose 3 of 5 folds; each sees a different 60% of the corpus.

**How much compute?** 1,536 oracle calls, 23 minutes, ten ~1M-parameter models. No cluster.

**Experimental phase?** Twenty-five of our hundred drawn uniformly, one vendor, one lab — MIC and HC50 across clinically relevant strains including MDR isolates.

**"I'd have to check."** Per-seed values behind slide 11 (on cluster scratch). Anything about measured potency, haemolysis or MDR-specific activity.

## Numbers

| | |
|---|---|
| Generators | 10 × 6 layers, width 128, 1,015,572 params |
| Generator corpus | 698 peptides; 3 of 5 homology-grouped folds each |
| Reward training | 2,492 assay contexts, 952 peptides, 7 targets |
| Reward, out of fold | Brier 0.2007 · ROC-AUC 0.6751 · AP 0.8261 |
| Descriptor baseline | Brier 0.1966 · ROC-AUC 0.6843 · AP 0.8185 |
| Search | 1,536 oracle calls, 23 min, no cluster → 100 parents |
| Library | 50,000 unique; lengths 27 (15,843) and 29 (34,157) |
| Top 100 | mean 0.878970, lower decile 0.867099 |
| Novelty | max reference similarity 0.6512, cap 0.8, vs 39,448 |
| Matched search | frozen 0.879012 · updating 0.878091 · GA 0.883499 |
| Updates accepted | 0 shipped · 63 published variant |
| Audit | 0 issues; 493/493 checksums |

*All activity values are internal model predictions. No wet-lab validation is claimed.*
