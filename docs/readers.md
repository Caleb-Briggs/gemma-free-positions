# Four MLP gates and vocabulary readouts

## Why read a position in more than one way?

In the volunteer article the apostrophe of `council’s` is a step away from a very easy next token. The [record for B:42:113](positions.md) looks like this.

| Reading | Leading pieces, spaces preserved inside code spans |
|---|---|
| J-lens at H45 | ` volunteer`, ` Volunteer`, `Volunteer`, ` volunteering`, ` volunteers`, `volunteer` |
| J-lens at H57 | ` gold`, ` Gold`, `Gold`, ` Bronze`, ` bronze`, `gold` |
| Direct at H57 | ` gold`, ` Gold`, `Gold`, ` bronze`, ` Bronze`, `ゴールド` |
| Actual next piece | `s` with 99.98% probability |

What does it mean to read “volunteer” halfway through a computation? A direct vocabulary reading uses the coordinate directions the model reads at the very end. If a direction is routinely transformed by later blocks, its eventual consequences can look quite different from its current projection. A Jacobian describes how a small change at one point in the computation would propagate. The J-lens uses a **typical** transformation of that kind to help interpret a state.

The saved fit averages over passages and source positions and sums effects across target positions. A direction that usually helps several later positions can therefore have a large reading. Which reader in *this* passage uses it, if any, is left unresolved. For comparison, the [timeshare record](later.md) includes the changes to each subsequent prediction when an earlier state is changed.

The progression from volunteering to the grade of an award is a plausible interpretation of the apostrophe. There is a second observation here. Whatever process turns the last reading into `s` can still do so with 99.22% probability when late access to earlier text is restricted. The role of the late blocks includes deciding what to do with information already at the position.

## How the probe arose

The original screen asked how much of a late MLP write could be attributed to variation already present in Late530 at H45 and carried through intervening layer scalars. For each neuron compare GeLU(g) × u with GeLU(g − gL) × (u − uL), where gL and uL are the carried contribution to gate and up. Multiply by the length of the down column with post-MLP gain, omitting norm-control dimensions, with normalization denominators frozen. This gives a within-layer ranking of a local algebraic change. A real edit can alter subsequent normalization, attention and other writes. See [the original algorithms](../reference/gates.md).

The search was exploratory. The same rows stood out at B24.46 (ever), B24.17 (2) and B22.19 (space). The retrospective contrast in [original-six.csv](../data/gates/original-six.csv) and [summary.json](../data/gates/summary.json) leaves out the five documents containing six inspected positions. The remaining 43 articles include 328 confident positions where the final winner is outside the H57 top 20, and 422 where it is in the top five. For each of 322,560 neurons, subtract the two groups' rates of the neuron ranking first in its own block.

The order is M53.14362, M55.10521, M52.19570 and M56.3193 (last two tied), then M57.17721. They lead at 90% and 98% confidence thresholds. Without the confidence filter the same four do **not** take the first four places. This specific comparison was designed after discovery. `compared.npz` stores ranked neuron IDs [15 blocks, 48 × 112 positions, top 24], alongside confidence, winner and its direct H57 reading. Every layer has 21,504 candidates.

## Reconstruct the score

Use [probe.py](../scripts/probe.py) with a local base checkpoint. Take each of those four gate rows times its pre-MLP norm gain and restrict to the ordered Late530 indices. In calibration.npz, μ and C are the H45 mean and population covariance of those coordinates on 96 C windows at offsets 16–127. The calibration rows are listed separately from the B evaluation windows.

1. Normalize each row w by the square root of wᵀ C w.
2. Average the four normalized rows, then normalize the average the same way to obtain u.
3. The score is (x − μ)ᵀu. The edit subtracts 4 C u from the H45 Late530 state. This is the direction associated with the score in the calibration data. It can alter correlated features too.

A high score measures a projection toward downstream gate rows. Actual neuronal activity depends on the later gate and up inputs. The covariance and membership lists are sufficient to reconstruct the axis with the local model, without sharing raw calibration texts or model weights.

## Causal checks

[spec.json](../data/gates/spec.json) gives the 169 original B-panel sites with score at least 3, offsets 16–127, and the arm order for `four-test.npz`. No confidence criterion. The array `top` holds up to 40 output IDs, `value` their log probabilities. Compare each arm's first ID with native.

| Arm | Change | Different winners |
|---|---|---:|
| every | Apply the full four-SD decrease | 39 |
| fourOnly | Expose only the four chosen units | 1 |
| fourZero | Zero those units in the native computation | 1 |
| fourHeld | Apply decrease, fix four activations at native | 9 |
| savePast | Apply decrease, restore original attention probabilities in blocks 57–59 | 3 |

Among the 39 changed winners, 36 return to the original ID under savePast. Each of the three exceptions was originally below 37% probability. This supports a role for late attention routing, with interaction between the four readers and other pathways. It does not establish that the probe uniquely measures a decision or that the four units are necessary for every natural case. `joint.npz` is a separate H52 replay on a score-enriched set of 1,795 positions. Use `conditions` and `d,t` to join to panels.npz. The frozen-mean MLP interventions change much more than four units. See the bottom of [the methods](../reference/gates.md).

## Three different readings

- **Direct H57.** Apply the learned final gain and tied unembedding to H57 after zeroing Norm53 on the reader input. Scalar RMS normalization does not change ranks. Use the whole vocabulary. The model's own prediction retains Norm53 and logit softcapping.
- **J-lens.** For the FineWeb200 fit, a row vector uses the transpose of the matrix labeled by the state depth. Subtract a specified reference mean for a centered state, zero Norm53, apply the matrix, apply final gain once and score using the tied vocabulary table. There is no second division by 200. H01–H59 map to H60 before final normalization. [Fit metadata](../data/lens/fit.json) records target and source windows and BF16 sensitivity.
- **Band reading.** The four apostrophe columns before H57 use copying-head outputs transported layer by layer. They differ from a direct J reading of the residual stream. [See the construction](cases.md#apostrophes).

## Other J-lens checks

Run `python scripts/readers.py`. The compact checks deliberately keep several historical protocols separate.

- Twelve starter examples. FineWeb200 recovers all 12 historical ordered top-six lists at H45 and H57. Substituting WikiText861 preserves 1/12 and 6/12 entire lists, with the top ID preserved 8/12 and 11/12. This tests reproducibility and sensitivity to fit.
- A separate 12-item benchmark at H30 and H45. Compare final-gain scoring to division by per-token reader row length without final gain. Their mean exact intersection among ten leaders on the native non-Norm state is 0.83 and 3.17 tokens respectively. The archived raw-no-gain arm helps separate these changes. See [reader protocol](../data/lens/reader-protocol.json), [arm order](../data/lens/conditions.json) and `variants-H*.npz` for the unfiltered top 20.
- Across 3,840 natural positions in 320 documents, a separate **token-normalized** study measures agreement of restricted readouts with full. At H30 Quiet600 retains 50.65% top-ten overlap, falling to 2.43% at H45. At H45 these are frozen earlier masks. [Protocol](../data/lens/protocol.json) and [population extension](../data/lens/population-ranking-protocol.json) explain which coordinates and means were included. Reader agreement and semantic accuracy are separate questions. A restricted projection by itself cannot show where the model uses a behavior.
