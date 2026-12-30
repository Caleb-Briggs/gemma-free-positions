# Data index

Fields and dimensions, generated with `python tools/index.py`. Axis interpretation is in the linked study guides. Read archives with `numpy.load(path, allow_pickle=False)`. The manifest covers all data files.

## apostrophes

[Study guide](cases.md)

### [cities.npz](../data/apostrophes/cities.npz)

| Field | Shape | Type |
|---|---|---|
| `names` | 21 | <U12 |
| `at` | 21 × 3 | int64 |
| `answer` | 21 × 3 | int64 |
| `p` | 21 × 3 | float32 |
| `target` | 132 | <U12 |
| `ids` | 132 | int64 |
| `readouts` | 21 × 3 × 132 | float32 |
| `rank` | 21 × 3 × 132 | int64 |
| `leaders` | 21 × 3 × 12 | int64 |
| `first_max_change` | scalar | float32 |

### [design.json](../data/apostrophes/design.json)

Keys include `cities`, `probe`

### [summary.json](../data/apostrophes/summary.json)

Keys include `prefixes`, `readouts`

### [tokens.json](../data/apostrophes/tokens.json)

3 entries.

### [vocab.json](../data/apostrophes/vocab.json)

357 entries.

## cohort

[Study guide](populations.md)

### [calibration-rows.json](../data/cohort/calibration-rows.json)

96 entries.

### [calibration.npz](../data/cohort/calibration.npz)

| Field | Shape | Type |
|---|---|---|
| `late` | 530 | int64 |
| `mean` | 530 | float64 |
| `covariance` | 530 × 530 | float64 |
| `n` | scalar | int64 |

### [masks.json](../data/cohort/masks.json)

Keys include `Quiet600`, `Other4193`, `Late530`, `Norm53`, `C2`, `C3`, `Rest`, `L417`, `R113`

### [panels.npz](../data/cohort/panels.npz)

| Field | Shape | Type |
|---|---|---|
| `p` | 144 × 128 | float32 |
| `z` | 144 × 128 | float64 |
| `rank` | 144 × 128 | int64 |
| `kind` | 144 × 128 | int64 |
| `s29` | 144 × 128 | float32 |
| `cls` | 144 × 128 | <U1 |
| `idle` | 144 × 128 | float32 |
| `bos_kl` | 144 × 128 | float32 |
| `top` | 144 × 128 | int64 |
| `read` | 144 × 128 × 6 | int64 |

### [restart.npz](../data/cohort/restart.npz)

| Field | Shape | Type |
|---|---|---|
| `doc` | 3265 | int64 |
| `pos` | 3265 | int64 |
| `input_id` | 3265 | int64 |
| `names` | 23 | <U12 |
| `ids` | 3265 × 23 × 4 | int32 |
| `lp` | 3265 × 23 × 4 | float32 |
| `kl` | 3265 × 23 | float32 |
| `tv` | 3265 × 23 | float32 |
| `other_available` | 3265 | bool |

## delta

[Study guide](cases.md)

### [copy-heads.npz](../data/delta/copy-heads.npz)

| Field | Shape | Type |
|---|---|---|
| `coef` | 60 × 32 × 7 | float32 |
| `groups` | 7 | <U5 |

### [cut-context.json](../data/delta/cut-context.json)

Keys include `rows`, `labels`, `modes`

### [cut.npz](../data/delta/cut.npz)

| Field | Shape | Type |
|---|---|---|
| `positive` | 40 × 3 × 7 × 8 × 15 | int32 |
| `blind` | 60 × 7 × 32 | bool |
| `mean_mass` | 37 × 40 × 3 × 7 × 32 | float32 |

### [cut2-context.json](../data/delta/cut2-context.json)

Keys include `rows`, `labels`, `modes`

### [cut2.npz](../data/delta/cut2.npz)

| Field | Shape | Type |
|---|---|---|
| `positive` | 40 × 3 × 7 × 8 × 15 | int32 |
| `blind` | 60 × 7 × 32 | bool |
| `mean_mass` | 37 × 40 × 3 × 7 × 32 | float32 |

### [cut3-context.json](../data/delta/cut3-context.json)

Keys include `rows`, `labels`, `modes`

### [cut3.npz](../data/delta/cut3.npz)

| Field | Shape | Type |
|---|---|---|
| `positive` | 40 × 3 × 7 × 8 × 15 | int32 |
| `blind` | 60 × 7 × 32 | bool |
| `mean_mass` | 37 × 40 × 3 × 7 × 32 | float32 |

### [leaders.json](../data/delta/leaders.json)

1,961 entries.

### [receiver.npz](../data/delta/receiver.npz)

| Field | Shape | Type |
|---|---|---|
| `positive` | 40 × 5 × 8 × 15 | int32 |
| `att` | 32 × 40 × 5 × 32 × 8 | float32 |
| `modes` | 5 | <U6 |
| `rows` | 40 | <U11 |
| `negative` | 32 × 32 | bool |
| `norm53` | 53 | int64 |

### [summary.json](../data/delta/summary.json)

Keys include `modes`, `distinct`, `cosine`, `rows`, `counts`, `leaders`

## gates

[Study guide](readers.md)

### [batman.json](../data/gates/batman.json)

Keys include `columns`, `rounded_gate_times_up`, `sites`

### [compared.npz](../data/gates/compared.npz)

| Field | Shape | Type |
|---|---|---|
| `ids` | 15 × 5376 × 24 | uint16 |
| `winner` | 5376 | int32 |
| `p` | 5376 | float32 |
| `read` | 5376 × 20 | int32 |

### [first-by-neuron.csv](../data/gates/first-by-neuron.csv)

6,047 rows. `layer`, `neuron`, `outside_20_n`, `in_5_n`, `difference_pp`

### [four-test.npz](../data/gates/four-test.npz)

| Field | Shape | Type |
|---|---|---|
| `terms` | 169 × 7 | int32 |
| `more` | 169 × 40 × 7 | float32 |
| `top` | 169 × 40 × 40 | int32 |
| `value` | 169 × 40 × 40 | float32 |

### [joint.npz](../data/gates/joint.npz)

| Field | Shape | Type |
|---|---|---|
| `d` | 1795 | int64 |
| `t` | 1795 | int64 |
| `conditions` | 19 | <U9 |
| `act52` | 1795 × 19 | float32 |
| `act53` | 1795 × 19 | float32 |
| `act55` | 1795 × 19 | float32 |
| `act56` | 1795 × 19 | float32 |
| `top` | 1795 × 19 × 3 | int64 |
| `prob` | 1795 × 19 × 3 | float32 |
| `kl` | 1795 × 19 | float32 |
| `lpfav` | 1795 × 19 | float32 |
| `read` | 1795 × 19 × 3 | int64 |
| `rank` | 1795 × 19 | int64 |

### [original-six.csv](../data/gates/original-six.csv)

2,160 rows. `article`, `token_index`, `layer`, `within_layer_rank`, `neuron`, `absolute_local_change`

### [spec.json](../data/gates/spec.json)

Keys include `tags`, `sites`

### [summary.json](../data/gates/summary.json)

Keys include `denominators`, `source_examples`, `handpicked`, `comparisons`, `under_other_scoring_rules`, `gate_correlations`, `p_active`, `above_3sd_without_winner_at_H57`, `single_gates`, `above_3sd_and_confident_keep_favorite_without_late_text`, `fresh_without_winner_at_H57`, `zero_differences_omitted_in_csv`, `definition`

## later

[Study guide](later.md)

### [labels.json](../data/later/labels.json)

Keys include `input`, `sha256`, `printed`

### [readers.npz](../data/later/readers.npz)

| Field | Shape | Type |
|---|---|---|
| `d` | 9 | int64 |
| `t` | 9 | int64 |
| `row` | 9 | int64 |
| `ref` | 9 | int32 |
| `F` | 9 | bool |
| `focus` | 5 × 2 | int64 |
| `ends` | 9 | int64 |
| `arms` | 11 | <U10 |
| `active` | 9 | int64 |
| `other` | 9 × 11 | int64 |
| `offset` | 10 | int64 |
| `written` | 5876 × 11 | float32 |
| `kl` | 5876 × 11 | float32 |
| `held_ids` | 9 × 3 × 30 | int32 |
| `held_rank` | 9 × 3 × 1 | int32 |
| `winner` | 5876 × 11 | int32 |
| `answers` | 9 | <U10 |
| `lens` | 9 × 3 × 6 | <U11 |
| `att0` | 3 × 11 × 32 × 503 | float16 |
| `att1` | 3 × 11 × 32 × 963 | float16 |
| `att2` | 3 × 11 × 32 × 915 | float16 |
| `att3` | 3 × 11 × 32 × 421 | float16 |
| `att4` | 3 × 11 × 32 × 181 | float16 |
| `att5` | 3 × 8 × 32 × 512 | float16 |
| `att6` | 3 × 8 × 32 × 999 | float16 |
| `att7` | 3 × 7 × 32 × 420 | float16 |
| `att8` | 3 × 7 × 32 × 962 | float16 |

## lens

[Study guide](readers.md)

### [conditions.json](../data/lens/conditions.json)

181 entries.

### [fit.json](../data/lens/fit.json)

Keys include `model`, `local_checkpoint_revision`, `fit`, `corpus`, `passages`, `run_id`, `source_positions_inclusive`, `target_positions_inclusive`, `axes`, `file_to_source`, `reduction`, `exported`, `protocol`, `collection_note`, `code_snapshot`, `reference`

### [natural-norm53-control.json](../data/lens/natural-norm53-control.json)

9 entries.

### [natural-population-rank-fidelity.json](../data/lens/natural-population-rank-fidelity.json)

300 entries.

### [paired.npz](../data/lens/paired.npz)

| Field | Shape | Type |
|---|---|---|
| `jlens45` | 12 × 6 | int32 |
| `jlens57` | 12 × 6 | int32 |
| `top` | 12 | int64 |
| `deaf` | 12 | float32 |

### [population-ranking-protocol.json](../data/lens/population-ranking-protocol.json)

Keys include `layers`, `n_positions`, `n_documents`, `selection`, `conditions`, `metric`, `reuse`, `paid_compute`, `new_model_inference`

### [protocol.json](../data/lens/protocol.json)

Keys include `question`, `cohort`, `layers`, `boundary`, `reader`, `geometry`, `scale`, `fidelity`, `head_margin`, `summary`, `caveats`

### [reader-comparison.npz](../data/lens/reader-comparison.npz)

| Field | Shape | Type |
|---|---|---|
| `doc` | 12 | int64 |
| `pos` | 12 | int64 |
| `ids` | 2 × 2 × 12 × 6 | int64 |
| `fits` | 2 | <U11 |
| `depths` | 2 | int64 |

### [reader-overlap.json](../data/lens/reader-overlap.json)

30 entries.

### [reader-protocol.json](../data/lens/reader-protocol.json)

Keys include `selection`, `entrances`, `supports`, `reader_definitions`, `source_definitions`, `norm_policy`, `position`, `ranking`, `output_centering`, `later_masks`

### [summary.json](../data/lens/summary.json)

90 entries.

### [variants-H30.npz](../data/lens/variants-H30.npz)

| Field | Shape | Type |
|---|---|---|
| `readers` | 3 | <U16 |
| `top20_ids` | 3 × 181 × 20 | int64 |
| `top20_scores` | 3 × 181 × 20 | float32 |
| `centered_vocabulary_lengths` | 3 × 181 | float64 |
| `vocabulary_score_means` | 3 × 181 | float64 |
| `best_alias_rank` | 3 × 181 | int64 |
| `best_alias_id` | 3 × 181 | int64 |
| `best_alias_score` | 3 × 181 | float32 |

### [variants-H45.npz](../data/lens/variants-H45.npz)

| Field | Shape | Type |
|---|---|---|
| `readers` | 3 | <U16 |
| `top20_ids` | 3 × 181 × 20 | int64 |
| `top20_scores` | 3 × 181 × 20 | float32 |
| `centered_vocabulary_lengths` | 3 × 181 | float64 |
| `vocabulary_score_means` | 3 × 181 | float64 |
| `best_alias_rank` | 3 × 181 | int64 |
| `best_alias_id` | 3 × 181 | int64 |
| `best_alias_score` | 3 × 181 | float32 |

## milan

[Study guide](cases.md)

### [cross-fixed.json](../data/milan/cross-fixed.json)

Keys include `prefix`, `positions`, `targets`, `model`, `max_relative_error`, `method`, `trials`

### [cross.json](../data/milan/cross.json)

Keys include `positions`, `targets`, `max_relative_error`, `conventions`, `trials`

### [delay.json](../data/milan/delay.json)

Keys include `prefix`, `target`, `alternatives`, `edits`, `coverage`, `paths`, `results`

### [milan.json](../data/milan/milan.json)

Keys include `model`, `source`, `prefix`, `rows`, `state_max_relative_error`, `lens`, `confidence`, `experiment`, `muted_values`, `movement`

### [visibility.json](../data/milan/visibility.json)

Keys include `model`, `source`, `tokens`, `mask`, `max_error`, `state_error`, `results`

## positions

[Study guide](positions.md)

### [jlens.npz](../data/positions/jlens.npz)

| Field | Shape | Type |
|---|---|---|
| `jlens45` | 48 × 128 × 6 | int32 |
| `jlens57` | 48 × 128 × 6 | int32 |

### [pieces.json](../data/positions/pieces.json)

54,287 entries.

### [sites.csv](../data/positions/sites.csv)

19,108 rows. `site`, `panel`, `doc`, `pos`, `input_id`, `favorite_id`, `p`, `z45`, `rank57`, `first57_id`, `class_b`, `idle_b`, `genre`, `mark417`, `screen_high`, `restart`, `four`, `switch`, `cause`, `trade`, `later`, `joint`, `words`, `kl`

## rank

[Study guide](populations.md)

### [composition-holdout.json](../data/rank/composition-holdout.json)

Keys include `bins`, `by_signal`, `high`, `top`, `primary`, `rank20`, `rank10k`, `matched`, `marker`, `exceptCommon`, `written`

### [composition-plan.json](../data/rank/composition-plan.json)

Keys include `purpose`, `sample`, `test`, `primary`, `secondary`

### [discovery.csv](../data/rank/discovery.csv)

8,512 rows. `doc`, `pos`, `archive`, `p`, `winner`, `z`, `p_muted`, `rank57`, `rank58`, `rank59`, `rank57_with_norm`

### [h57-h59-median-rank.csv](../data/rank/h57-h59-median-rank.csv)

18 rows. `lower_pct`, `upper_pct`, `midpoint_pct`, `positions`, `H57_median`, `H57_first`, `H57_outside_20`, `H57_outside_1000`, `H58_median`, `H58_first`, `H58_outside_20`, `H58_outside_1000`, `H59_median`, `H59_first`, `H59_outside_20`, `H59_outside_1000`, `H58_outside_1000_to_H59_first`

### [holdout.csv](../data/rank/holdout.csv)

4,216 rows. `doc`, `pos`, `archive`, `p`, `winner`, `rank57`, `z`, `s29`, `p_muted`, `winner_muted`

### [rescue-plan.json](../data/rank/rescue-plan.json)

Keys include `question`, `test`, `notes`

### [rescue.json](../data/rank/rescue.json)

Keys include `primary`, `labels`

### [rescue.npz](../data/rank/rescue.npz)

| Field | Shape | Type |
|---|---|---|
| `doc` | 1132 | int64 |
| `pos` | 1132 | int64 |
| `ids` | 1132 × 35 × 5 | int32 |
| `lp` | 1132 × 35 × 5 | float32 |
| `target_ids` | 1132 × 4 | int64 |
| `target_lp` | 1132 × 35 × 4 | float32 |
| `available` | 1132 × 2 × 2 | bool |
| `other` | 1132 × 2 | int32 |

## switch

[Study guide](switch.md)

### [activations.npz](../data/switch/activations.npz)

| Field | Shape | Type |
|---|---|---|
| `g` | 880 × 128 | float32 |
| `u` | 880 × 128 | float32 |
| `h` | 880 × 128 | float32 |
| `w` | 880 × 128 | float32 |
| `top_pos` | 40 × 2 | int64 |
| `tokens` | 40 | <U13 |

### [cause.npz](../data/switch/cause.npz)

| Field | Shape | Type |
|---|---|---|
| `d` | 518 | int64 |
| `t` | 518 | int64 |
| `F` | 518 | bool |
| `ref` | 518 | int32 |
| `arms` | 25 | <U11 |
| `end_ids` | 518 × 25 × 2 × 5 | int32 |
| `end_val` | 518 × 25 × 2 × 5 | float32 |
| `end_gold` | 518 × 25 × 2 × 1 | float32 |
| `read_ids` | 518 × 25 × 6 | int32 |
| `read_rank` | 518 × 25 × 1 | int32 |
| `score45` | 518 × 25 | float32 |
| `dep` | 518 | bool |
| `covered` | 518 | bool |
| `current` | 518 | int64 |

### [donors.npz](../data/switch/donors.npz)

| Field | Shape | Type |
|---|---|---|
| `source_doc` | 1252 | int64 |
| `source_pos` | 1252 | int64 |
| `is_of` | 1252 | bool |
| `next_is_the` | 1252 | bool |
| `own` | 11 | int64 |
| `answer` | 11 | int64 |
| `labels` | 11 | <U10 |
| `p1` | 1252 | float64 |
| `p2` | 1252 | float64 |
| `p_the` | 1252 | float64 |
| `early0` | 5 | <U10 |
| `full0` | 8 | <U11 |
| `z0` | 5 × 1252 | float32 |
| `top0` | 8 × 1252 | int32 |
| `lp0` | 8 × 1252 | float32 |
| `target0` | 8 × 1252 | float32 |
| `cut0` | 5 × 1252 | float32 |
| `cut_top0` | 5 × 1252 | int32 |
| `lens0` | 5 × 1252 | int32 |
| `early1` | 5 | <U10 |
| `full1` | 8 | <U11 |
| `z1` | 5 × 1252 | float32 |
| `top1` | 8 × 1252 | int32 |
| `lp1` | 8 × 1252 | float32 |
| `target1` | 8 × 1252 | float32 |
| `cut1` | 5 × 1252 | float32 |
| `cut_top1` | 5 × 1252 | int32 |
| `lens1` | 5 × 1252 | int32 |
| `early2` | 5 | <U10 |
| `full2` | 8 | <U11 |
| `z2` | 5 × 1252 | float32 |
| `top2` | 8 × 1252 | int32 |
| `lp2` | 8 × 1252 | float32 |
| `target2` | 8 × 1252 | float32 |
| `cut2` | 5 × 1252 | float32 |
| `cut_top2` | 5 × 1252 | int32 |
| `lens2` | 5 × 1252 | int32 |
| `early3` | 5 | <U10 |
| `full3` | 8 | <U11 |
| `z3` | 5 × 1252 | float32 |
| `top3` | 8 × 1252 | int32 |
| `lp3` | 8 × 1252 | float32 |
| `target3` | 8 × 1252 | float32 |
| `cut3` | 5 × 1252 | float32 |
| `cut_top3` | 5 × 1252 | int32 |
| `lens3` | 5 × 1252 | int32 |
| `early4` | 1 | <U4 |
| `full4` | 4 | <U11 |
| `z4` | 1 × 1252 | float32 |
| `top4` | 4 × 1252 | int32 |
| `lp4` | 4 × 1252 | float32 |
| `target4` | 4 × 1252 | float32 |
| `cut4` | 1 × 1252 | float32 |
| `cut_top4` | 1 × 1252 | int32 |
| `lens4` | 1 × 1252 | int32 |
| `early5` | 1 | <U4 |
| `full5` | 4 | <U11 |
| `z5` | 1 × 1252 | float32 |
| `top5` | 4 × 1252 | int32 |
| `lp5` | 4 × 1252 | float32 |
| `target5` | 4 × 1252 | float32 |
| `cut5` | 1 × 1252 | float32 |
| `cut_top5` | 1 × 1252 | int32 |
| `lens5` | 1 × 1252 | int32 |
| `early6` | 1 | <U4 |
| `full6` | 4 | <U11 |
| `z6` | 1 × 1252 | float32 |
| `top6` | 4 × 1252 | int32 |
| `lp6` | 4 × 1252 | float32 |
| `target6` | 4 × 1252 | float32 |
| `cut6` | 1 × 1252 | float32 |
| `cut_top6` | 1 × 1252 | int32 |
| `lens6` | 1 × 1252 | int32 |
| `early7` | 1 | <U4 |
| `full7` | 4 | <U11 |
| `z7` | 1 × 1252 | float32 |
| `top7` | 4 × 1252 | int32 |
| `lp7` | 4 × 1252 | float32 |
| `target7` | 4 × 1252 | float32 |
| `cut7` | 1 × 1252 | float32 |
| `cut_top7` | 1 × 1252 | int32 |
| `lens7` | 1 × 1252 | int32 |
| `early8` | 1 | <U4 |
| `full8` | 4 | <U11 |
| `z8` | 1 × 1252 | float32 |
| `top8` | 4 × 1252 | int32 |
| `lp8` | 4 × 1252 | float32 |
| `target8` | 4 × 1252 | float32 |
| `cut8` | 1 × 1252 | float32 |
| `cut_top8` | 1 × 1252 | int32 |
| `lens8` | 1 × 1252 | int32 |
| `early9` | 1 | <U4 |
| `full9` | 4 | <U11 |
| `z9` | 1 × 1252 | float32 |
| `top9` | 4 × 1252 | int32 |
| `lp9` | 4 × 1252 | float32 |
| `target9` | 4 × 1252 | float32 |
| `cut9` | 1 × 1252 | float32 |
| `cut_top9` | 1 × 1252 | int32 |
| `lens9` | 1 × 1252 | int32 |
| `early10` | 1 | <U4 |
| `full10` | 4 | <U11 |
| `z10` | 1 × 1252 | float32 |
| `top10` | 4 × 1252 | int32 |
| `lp10` | 4 × 1252 | float32 |
| `target10` | 4 × 1252 | float32 |
| `cut10` | 1 × 1252 | float32 |
| `cut_top10` | 1 × 1252 | int32 |
| `lens10` | 1 × 1252 | int32 |

### [inputs.json](../data/switch/inputs.json)

54 entries.

### [kl.npz](../data/switch/kl.npz)

| Field | Shape | Type |
|---|---|---|
| `top` | 526 × 4 | int64 |
| `gold` | 526 × 4 | float64 |
| `tv` | 526 | float64 |
| `kl` | 526 × 6 | float64 |
| `names` | 6 | <U16 |
| `conditions` | 4 | <U13 |
| `d` | 526 | int64 |
| `t` | 526 | int64 |
| `ref` | 526 | int32 |
| `row` | 526 | int64 |
| `archive_top` | 526 × 4 | int32 |
| `archive_p` | 526 × 4 | float64 |

### [messages.npz](../data/switch/messages.npz)

| Field | Shape | Type |
|---|---|---|
| `donor` | 2 | int64 |
| `v26` | 2 × 256 | float32 |
| `v28` | 2 × 256 | float32 |
| `fixed_gate` | 12 × 21504 | float32 |

### [pirates.npz](../data/switch/pirates.npz)

| Field | Shape | Type |
|---|---|---|
| `variants` | 11 | <U14 |
| `finish` | 4 | <U5 |
| `amplitude` | scalar | float32 |
| `unit26` | 4 | float32 |
| `at26` | 4 | float32 |
| `unit28` | 4 | float32 |
| `at28` | 4 | float32 |
| `read29` | 11 | float32 |
| `unit29` | 11 | float32 |
| `unit35` | 11 | float32 |
| `unit38` | 11 | float32 |
| `unit39` | 11 | float32 |
| `unit40` | 11 | float32 |
| `unit41` | 11 | float32 |
| `end_ids` | 11 × 4 × 10 | int32 |
| `end_val` | 11 × 4 × 10 | float32 |
| `end_gold` | 11 × 4 × 1 | float32 |
| `read_ids` | 11 × 8 | int32 |
| `read_val` | 11 × 8 | float32 |
| `read_gold` | 11 × 1 | float32 |
| `read_rank` | 11 × 1 | int32 |
| `advance_labels` | 493 | <U23 |
| `candidates` | 7 × 3 | float64 |
| `advance_native_logp` | 493 | float32 |
| `advance_native_top` | 493 | int32 |
| `advance_muted_logp` | 493 | float32 |
| `advance_muted_top` | 493 | int32 |
| `notice_labels` | 456 | <U22 |
| `notice_native_logp` | 456 | float32 |
| `notice_native_top` | 456 | int32 |
| `notice_muted_logp` | 456 | float32 |
| `notice_muted_top` | 456 | int32 |

### [screen.npz](../data/switch/screen.npz)

| Field | Shape | Type |
|---|---|---|
| `p` | 204 × 512 | float32 |
| `mark` | 204 × 512 | float16 |
| `kinds` | 204 | <U8 |
| `word_in` | 204 × 512 | bool |
| `word_out` | 204 × 512 | bool |
| `top8` | 204 × 512 | bool |

### [switch.npz](../data/switch/switch.npz)

| Field | Shape | Type |
|---|---|---|
| `d` | 1868 | int64 |
| `t` | 1868 | int64 |
| `F` | 1868 | bool |
| `ref` | 1868 | int32 |
| `arms` | 14 | <U11 |
| `end_ids` | 1868 × 14 × 3 × 5 | int32 |
| `end_val` | 1868 × 14 × 3 × 5 | float32 |
| `end_gold` | 1868 × 14 × 3 × 1 | float32 |
| `read_ids` | 1868 × 14 × 8 | int32 |
| `read_rank` | 1868 × 14 × 1 | int32 |
| `score45` | 1868 × 14 | float32 |
| `ends` | 3 | <U5 |
| `dep` | 1868 | bool |
| `source` | 1868 | int64 |
| `has` | 1868 | bool |
| `rival` | 1868 | int64 |
| `oldshift` | 1868 | bool |
| `oldmark` | 1868 | float64 |
| `s29` | 1868 | float32 |
| `covered` | 1868 | bool |
| `current` | 1868 | int64 |

### [trade.npz](../data/switch/trade.npz)

| Field | Shape | Type |
|---|---|---|
| `d` | 519 | int64 |
| `t` | 519 | int64 |
| `F` | 519 | bool |
| `ref` | 519 | int64 |
| `index` | 519 | int64 |
| `arms` | 6 | <U8 |
| `the` | 8 | int64 |
| `path` | 56 × 2 | int64 |
| `path_ids` | 56 × 29 × 2 × 2 × 6 | int32 |
| `path_logp` | 56 × 29 × 2 × 2 × 2 | float32 |
| `path_lp` | 56 × 29 × 2 × 2 × 6 | float32 |
| `home_ids` | 519 × 6 × 2 × 6 | int32 |
| `home_logp` | 519 × 6 × 2 × 2 | float32 |
| `home_lp` | 519 × 6 × 2 × 6 | float32 |
| `held_rank` | 519 × 6 × 1 | int32 |
| `held_ids` | 519 × 6 × 8 | int32 |
| `pair` | 4860 × 2 | int64 |
| `exchange_ids` | 4860 × 6 × 6 | int32 |
| `exchange_lp` | 4860 × 6 × 6 | float32 |
| `exchange_logp` | 4860 × 6 × 2 | float32 |
| `current` | 519 | int64 |
| `answers` | 8 | <U10 |
| `prev` | 8 | <U3 |
| `kl_five` | 5 | float32 |

### [words.npz](../data/switch/words.npz)

| Field | Shape | Type |
|---|---|---|
| `d` | 676 | int64 |
| `t` | 676 | int64 |
| `F` | 676 | bool |
| `ref` | 676 | int32 |
| `arms` | 11 | <U10 |
| `end_ids` | 676 × 11 × 2 × 5 | int32 |
| `end_val` | 676 × 11 × 2 × 5 | float32 |
| `end_gold` | 676 × 11 × 2 × 1 | float32 |
| `read_ids` | 676 × 11 × 8 | int32 |
| `read_rank` | 676 × 11 × 1 | int32 |
| `score45` | 676 × 11 | float32 |
| `pair` | 7698 × 2 | int64 |
| `exchange_ids` | 7698 × 4 × 6 | int32 |
| `exchange_lp` | 7698 × 4 × 6 | float32 |
| `exchange_logp` | 7698 × 4 × 2 | float32 |
| `kind` | 204 | <U8 |
| `mark` | 676 | float16 |
| `confidence` | 676 | float32 |
| `old29` | 676 | float16 |
| `early` | 676 | int64 |
| `traded` | 4 | <U6 |
| `read29` | 676 × 11 | float32 |
| `err59` | 676 | float32 |
| `current` | 676 | int64 |
| `input_piece` | 676 | <U13 |
| `predicted_piece` | 676 | <U16 |

## titles

[Study guide](titles.md)

### [inputs.json](../data/titles/inputs.json)

Keys include `outputs/free-20261226/fifth.npz`, `outputs/free-20261226/returning.npz`

### [repeat.npz](../data/titles/repeat.npz)

| Field | Shape | Type |
|---|---|---|
| `x` | 168 × 128 | int32 |
| `L` | 168 | int64 |
| `phrase` | 168 | <U31 |
| `path` | 168 | <U31 |
| `items` | 168 × 3 | int64 |
| `at` | 168 × 6 | int64 |
| `hint_ids` | 168 × 6 × 12 | int32 |
| `hint_val` | 168 × 6 × 12 | float32 |
| `z45` | 168 × 6 | float32 |
| `choice` | 15 | <U10 |
| `pr` | 168 × 6 × 15 × 3 | float32 |
| `ids` | 168 × 6 × 15 × 6 | int32 |
| `val` | 168 × 6 × 15 × 6 | float32 |
| `kl` | 168 × 6 × 15 × 1 | float32 |
| `tv` | 168 × 6 × 15 × 1 | float32 |

### [swap.npz](../data/titles/swap.npz)

| Field | Shape | Type |
|---|---|---|
| `row` | 42 | int64 |
| `arm` | 56 | int64 |
| `closing` | 3 | <U5 |
| `level` | 56 | int64 |
| `high` | 56 | int64 |
| `op` | 56 | <U8 |
| `name` | 56 | <U11 |
| `at` | 42 | int64 |
| `earlier` | 42 | int64 |
| `word0` | 42 | int64 |
| `word1` | 42 | int64 |
| `prefix` | 42 | <U216 |
| `mark` | 42 × 56 | float32 |
| `draft_ids` | 42 × 56 × 10 | int32 |
| `draft_val` | 42 × 56 × 10 | float32 |
| `out_ids` | 42 × 56 × 3 × 10 | int32 |
| `out_val` | 42 × 56 × 3 × 10 | float32 |
| `chance` | 42 × 56 × 3 × 2 | float32 |

### [tokens.json](../data/titles/tokens.json)

4,757 entries.
