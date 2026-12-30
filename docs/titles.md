# How much does the first mention matter?

Run `python scripts/titles.py`. These synthetic cases use 21 title pairs with single-token endings. Each pair shares the same prefix and story frame. The reader being tested is the last position before the ending, such as `and` in *Pride and …*. In the restricted condition it attends only to itself, BOS and the first text token in blocks 57–59. The softmax renormalizes.

## What sets up reliance on late help?

In the *Politics* story, the earlier `Politics` is 23 tokens back. Let only the second `and` see the keys and values of `Prejudice` there in blocks 0–56. All other positions see the actual text. Restore the actual prefix for the last three blocks, or apply the restriction.

| What the second `and` sees early | H57 first read | Final P(Politics) | P(Politics) restricted |
|---|---|---:|---:|
| Politics | ` politics` | 99.09% | 99.46% |
| Prejudice | ` Jane` | 98.29% | 0.0056% |

Across the 21 alternate endings, 21 win with normal attention and 16 under restriction before editing. Giving the reader the canonical ending at that one earlier location changes those counts to 19 and zero. The early cue can separate the decision to rely on late information from the answer ultimately retrieved. The intervention changes all heads for this edge. Other routes could contribute.

## Does repetition suffice?

Compare a history of the same canonical ending, the same alternate ending, or another title's canonical ending reassigned by a fixed rotation. Count the titles where the designated ending wins normally and loses under restriction.

| Past ending | Mention 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|
| Canonical | 19 | 20 | 20 | 20 | 21 |
| Alternate | 5 | 10 | 11 | 17 | 10 |
| Rotated | 4 | 13 | 10 | 18 | 13 |

The denominator is always 21. On mention four, only 20 alternate and 20 rotated endings win normally. The sentence frame changes with mention number. These trajectories are nonmonotone. Even in *Pride and Politics*, restriction collapses the probability on mention three, leaves it above 60% on mention four and drops it to 0.143% on mention five. On that fifth mention the top H57 readings are Darcy, Lizzy and Elizabeth. The four-gate score and late dependence can disagree.

## Reanalyze

- [repeat.npz](../data/titles/repeat.npz) stores 21 prefixes × eight histories. `x` contains input IDs up to length `L`. `at` indexes the six readers. Each digit of `path` selects one of three endings in `items` printed after the corresponding reader. At mention five only the first four digits are in the past. The sixth ending is never printed. Repeated identical prefixes are shared evidence.
- `pr` contains natural log probabilities indexed by history, mention, intervention and ending. `ids` and `val` give the top six IDs and log probabilities. `kl` is full-vocabulary divergence from native in millinats. `tv` is total variation. `z45` is the H45 four-gate score. `hint_ids` and `hint_val` are direct H57 rankings and scores with final gain and Norm53 omitted.
- The 15 retained `choice` conditions keep both sinks and self. P is the immediate predecessor, T an earlier reader and S a printed ending. `priorT`, `printed`, `earlier` and `usual` permit T, S, both, or both plus P. `lastS`, `lastT` and `firstS` select single occurrences. `exceptBoth` excludes T and S. `rest` excludes those and P.
- [swap.npz](../data/titles/swap.npz) contains the second mention for each of 42 prefixes, canonical then alternate in each pair. `row` and `arm` preserve original indices. `name` gives the edited source (live, S, P or all earlier positions), `op` the K/V substitution and `level` through `high` the inclusive block interval. `closing` gives the late prefix (home, opposite or restricted). `chance` is indexed by prefix, arm, closing and ending (word0 canonical, word1 alternate). It stores natural log probabilities. `out_ids` and `out_val` retain top-ten IDs and log probabilities. `mark` is the H45 score and `draft_ids` and `draft_val` give direct H57 readings before the late intervention.
- [tokens.json](../data/titles/tokens.json) decodes individual result IDs. Match by ID because several IDs can look alike. [Source checksums](../data/titles/inputs.json) and [export code](../tools/export_titles.py) trace these slices to the original fifth.py and returning.py runs. Routine checks use only NumPy and the included arrays.
