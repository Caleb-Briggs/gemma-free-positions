# Definitions, comparison groups and causal tests

## What “free” can mean

The working hypothesis is that some positions can spend much of their computation on other work while an earlier position supplies the immediate answer. No single operational definition measures all of that.

| Study | Selection | What would be circular? |
|---|---|---|
| H45 gate probe | A continuous [score](readers.md), sometimes thresholded at 3 SD | Treating high alignment to those gate rows as fresh evidence for that alignment. The rows were found after looking at unusual H57 cases. |
| Main likely free (F) vs ordinary (O) | Score, H57 rank, nonresting and confidence as below | Discovering a bad H57 rank in F or a good rank in O. The 23 intervention results are separate measurements. |
| 380-window confidence study | Confidence and test-window eligibility, then split on retained probability under fixed attention | Reporting loss of confidence under the very same mute as an independent result. |
| Independent switch | Separate word-start screen plus dependence on a late mask | Treating original loss of the top token under that mask as surprising. The early edit is still a test. See [details](switch.md). |
| Synthetic Δ | Average H25 at positions selected by H45 alone | Treating a high-score average as pure evidence of a unique trust signal. It may contain anything correlated with the score. |

A score that generalizes could directly track a mechanism controlling late attention. This possibility survives held-out validation. Stronger evidence comes from how the same position behaves under multiple interventions with the text unchanged.

## Recreate the two groups

[panels.npz](../data/cohort/panels.npz) has shape [144,128] plus a rank axis on `read`. Documents 0–47 are B0–47. Documents 48–143 are B1000–1095. The final favorite is the unedited top token. The one-based `rank` field gives its position in the full-vocabulary direct H57 lens. The original program counted the number of scores strictly above it. The exporter added one.

Use positions 8–119 inclusive, `idle < .5`, and unedited confidence `p >= .90`.

- F requires `z > 2.5` and `rank > 20`. Of 445 cases, 228 lose the top token under the late mask.
- O requires `z < 1` and `rank <= 5`. Only one of 1,423 loses the top token.
- The original stored F label itself has no confidence filter. Apply one explicitly. The group means use those stored labels. Several hundred other confident positions lie outside both groups.
- `kind` uses the order word, join, digit, whitespace, other. `s29` is a separate early marker. `bos_kl` restricts attention to BOS and self. The principal analysis also allows the first text token.

Remove rank and resting criteria while retaining confidence and token range. Of 451 high-score positions, 445 are outside the top 20. Among 2,117 low-score positions, 517 are outside it. Mean late-mask KL moves from 3,277 vs 13.3 to 3,287 vs 104 millinats. The ordinary control is more sensitive to this selection. Run `python scripts/populations.py` or change `--low`, `--high`, `--confidence`. These new cuts reclassify recipients while leaving donor means fixed.

## Replacing one state

[restart.npz](../data/cohort/restart.npz) includes every eligible confident position and supplementary controls. Join to panels with `doc,pos`. Axes are case × arm × top rank for `ids` and natural log probabilities `lp`. The program computes full-vocabulary KL(clean ∥ arm) × 1,000 in millinats and total variation before retaining the top four. A pass requires the same winner and an absolute change in its probability strictly below 0.05. This is an absolute five percentage point tolerance.

Donor states come from the opposite panel. Preserve all earlier positions. At H49 replace the position by the mean of F, O or all eligible-window states. Restore the indicated coordinates. C2 is the 165-coordinate intersection with Quiet600. See [masks](../data/cohort/masks.json) and [archived code](../reference/cohort.md).

- `F:C2` uses the position's own H49 C2, passing at 440/445 F and 295/1,423 O.
- `F:C2@2` uses its H2 C2, centered and scaled by opposite-panel coordinate means and SDs to the H49 distribution. This passes at 429/445 and 290/1,423. H2 can already carry context. `F:C2@2other` uses the first occurrence of the same input token on the opposite panel. Condition on `other_available`. It passes at 346/356 and 193/801.
- `F:rand` restores a fixed random set of 165 Other coordinates, seed 2431. `F:misplaced` takes C2 from random F states. `one:C2` uses a single donor.
- `alone` restricts the position in blocks 57–59 to BOS, the first text token and self via pre-softmax masking. `F:C2-alone` combines this with H49 C2 restoration. `F:C2-endonly` restricts blocks 49–56 instead, then permits normal late attention.

### A conditional routing check

Among the **295 O positions passing F:C2**, the unpatched late restriction retains 295 winners and 285 within five points. Combining the patch with that restriction leaves 81 winners and just 18 within five points. Restricting 49–56 instead leaves 291 winners and 200 within five points. This is a post hoc subgroup selected for surviving the patch. It shows a change in sensitivity after the patch. It cannot show what the unpatched position actually used in the original run. Across the main groups, 1,375/1,423 O see more KL from the H2 patch and 431/445 F see more from the late restriction.

## The confidence curves

[Discovery](../data/rank/discovery.csv) covers positions 16–127 of 76 windows. For each unedited winner, rank the same ID at H57, H58 and H59. In the 124 most confident cases (at least 99.99%), H59's median rank is 1, yet 31 are beyond rank 20. `rank57_with_norm` is a reader sensitivity check.

[Holdout](../data/rank/holdout.csv) includes 4,216 positions at least 98% confident from 380 windows after excluding overlaps with the original panel. Each row’s `archive` is a C-window index. Both CSV files use `p_muted` for the original favorite after zeroing earlier text values while **holding the original attention probabilities fixed**. BOS and live self retain their values. This differs from the renormalized mask above.

Group by retained probability below .1, above .9 or in between. The [protocol](../data/rank/composition-plan.json) compares confidence 98% to below 99.5% against 99.9% and up. In each band, the rate of H57 rank above 1,000 equals the sum of group share times group rate. Sum the share differences times average group rates for the composition term. Reverse those roles for the within-group term. The increase of 35.78 points splits into 27.43 and 8.34 points respectively (rounded). Both matter. [Saved results](../data/rank/composition-holdout.json) include 4,000 whole-window bootstrap draws summarized as intervals.

Of 1,132 positions below .1 after muting, restoring the last three previous values alone brings 916 above .9. Restoring occurrences of the current input and their successors alone brings 295 above .9. Either separate trial succeeds at 1,085 positions. Restoring the union in one run succeeds at 1,111. These are different questions. Use [rescue labels](../data/rank/rescue.json) with `target_lp[:,:,0]` in rescue.npz. Compare fixed, live-weight and pre-softmax variants. [Mask definitions](../reference/rank.md) and [original plan](../data/rank/rescue-plan.json) are included.
