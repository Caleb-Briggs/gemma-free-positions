# When a position changes how it gets its answer

Run `python scripts/switch.py --tokens --depths` from the repository root. NumPy suffices. The script reconstructs the screen, checks winner IDs across replays, counts the exchanges and prints both averaging conventions. [Original method excerpts](../reference/switch/methods.md) give the intervention arithmetic.

The question is whether a prediction survives an additional change to late attention. A position can keep its winning word yet become much less sensitive to the cut. This leaves open how much work it does internally and how much it retrieves from other positions earlier.

## What changes

At blocks 26 and 28, use query heads 3 and 13 respectively (all indices zero based). Replace only the normalized value from the immediately preceding position to the current query in that head. The donor is the `of` in “300 meters of the property”, row 829 of the exploratory donor pool. Its successor has H45 score −0.219 and `property` first at H57. That successor is at position 121, outside the original population window. The preceding token in the receiving passage can be `of`, `to`, `in`, or anything else.

For each edited head, add $p(t,t-1)(v_{donor}-v_{t-1})$ to the weighted sum before the output projection. Use the attention weights of the current run. Block 28 may already have changed because of the block 26 intervention. Preserve the other query heads, including those sharing the same KV head. Repeat separately for each tested position with a clean causal prefix.

For the main late cut, in blocks 57–59 mask positions 2 through $t-1$ before softmax at the query only. Keep BOS, the first text token, and self. Allow attention to redistribute. The earlier Pirates and donor searches use a different intervention described below.

## What counts as a switch

| Panel | Screened high | Lost the winner on the cut | Recovered under cut and kept intact | Above 90% after recovery |
|---|---:|---:|---:|---:|
| First 144 windows | 445 | 228 | 74 | 62 |
| Separate 204 windows | 526 | 312 | 149 | 128 |

The reference is the model's own intact favorite. It can differ from the printed continuation. Membership in the 149 requires preserving that winner with full attention. Checking all 526 shows zero flips even outside this subset. In 16 of the 149, the winning token gets under 50% without help. Only 104 of 149 also meet the numerical ordinary thresholds after editing (four-gate score below 1 and direct H57 rank at most 5).

* Original panel. Use the 445 likely free rows from the main 144-window comparison. Of the 228 that lose their original favorite, 64/151 switch when the best single source of late help is the immediate predecessor, against 10/77 otherwise. This subgroup analysis is exploratory.
* Separate panel. Twelve 512-token windows per genre, 17 genres. Select offsets 8–510, clean favorite probability at least .9, both input and favorite matching a space followed by one or more ASCII letters (pieces may be partial words). Require H45 mark above .8 and favorite absent from the direct H57 top eight. The mark projects the SD-scaled L417 coordinates on the difference of reference free and ordinary means, anchored at 0 for the ordinary mean and 1 for the free mean. See the starter's `mark45`. It differs from the four-gate z score. The 526 occur in 136 documents. Of the 312 requiring help, 261 have an input other than ` the`, with 118 successes. New texts test transfer of a previously chosen intervention. Different screens and reused articles limit direct comparisons. The poor H57 ranking of this sample is guaranteed by selection.
* A separate fixed gate edit recovers 161/228 and 276/312. It subtracts the same vector of gate preactivation offsets at blocks 29–40, calibrated using a direction from 43 repeated-phrase comparisons, block scalars, norm ratios and a 1.7-unit target separation. On the original panel a random-sign version also recovers 60/228. Compare `cause.npz` arms `fixed.sham`, `fixed.up`, `fixed.256`. Editing gates could change computation directly without reconstructing the natural decision.

### The reverse test

At ordinary positions substitute the same two heads' values from the `of` in “My rating: 4 of 5 stars” (donor 428). Count positions keeping their original favorite with full attention and losing it under the cut only after editing. The effect is concentrated among ordinary positions that tolerated the H49 free-mean plus H2 C2 replacement (under five percentage points change). **36/290** switch in that subset against **4/1,133** elsewhere. The latter denominator includes one position that already lost its winner under the cut. The H49 subset is selected on a different intervention, so this is an association among responses. The donors were chosen exploratorily. These are two different messages, not exact inverses of one operation.

### Which KL?

Let A, B, C, D denote native intact, native restricted, edited intact and edited restricted. Means and medians below are over **all 312 originally dependent** positions. Entries are $1000 D_{KL}(P_{left} \Vert P_{right})$ in millinats, measured over the full vocabulary in a separate replay.

| Question | Pair | Mean | Median |
|---|---|---:|---:|
| Effect of the two messages, intact | A to C | 1.47 | 0.116 |
| Effect of the two messages, restricted | B to D | 5,833 | 2,356 |
| Effect of the cut before editing | A to B | 8,675 | 7,862 |
| Effect of the cut after editing | C to D | 4,215 | 2,176 |

On the 149 successes the last median becomes 1.81, conditioning on recovery. All four winner IDs matched the earlier run. The largest absolute reference probability discrepancy was below .002. A saved top-five list cannot reconstruct a full-vocabulary KL.

## Does the answer travel?

Copy the entire source residual at a chosen boundary into a destination with the same current token but a different favorite. Run on the destination prefix from then on, with its own positions and keys. In the five examples (`essence`, `next`, `way`, `Third`, `face`), all 20 directed H57 transfers give the destination answer before the edit and the source answer afterward. At H40 all 20 edited transfers follow the destination. By H51, 14/20 carry the source answer with full attention and 20/20 with the late cut. By H56 both reach 20/20. Restoring late attention changes 66/580 edited winners, always toward the destination. These depths share trajectories.

For the independent panel, take all 7,698 ordered same-token pairs from different documents with different favorites, and retain the 5,992 where both queries originally needed help. Normal late attention stays available.

| H57 transfer | Source wins | Destination wins | Neither |
|---|---:|---:|---:|
| Native | 0 | 5,962 | 30 |
| Two edited messages | 2,936 | 3,027 | 29 |

The 5,992 pairs use only 190 source positions. Grouping by the source's observed recovery at home is descriptive. Among successes, the source wins 2,936/3,430 exchanges (85.6%, or 83.7% weighting each source equally). Among failures, 0/2,562. The edit does not make a position immune to later context.

## Pirates and two different late cuts

At B37.124 (`of`), remove neuron M14.6761's residual write holding the post-MLP denominator fixed. Only B37.125 (`the`) sees the edited predecessor until H57. Restore the real prefix at H57. The measured answer is ` Caribbean` (ID 29119).

| Late condition | Native | Neuron removed |
|---|---:|---:|
| Full | 97.696% | 97.198% |
| Keep BOS and self values at the full run's attention weights | 0.939% | 96.554% |
| Mask before softmax, keeping BOS, first token and self | 9.995% | 96.730% |

The latter two change both sink access and renormalization. Under the last mask even the unedited favorite still wins. The claim here concerns probability, not a categorical flip under every test. Also B37.125 is outside the main selection window and has H45 score 1.73 and H57 rank 2. Treat it as a mechanistic example. In the fixed-weight test, exposing only the changed two values yields 96.69%, only their changed keys 0.92%. The four biggest positive activations in the 880 distinct windows all come from this same document. This limits any claim that the unit reliably identifies this phrase across contexts.

## Data map

All files below are in [data/switch](../data/switch). Use `np.load(path, allow_pickle=False)`. A top-list's last axis contains candidates. IDs are raw vocabulary IDs. The ranking fields in these **switch files** count tokens strictly ahead, so add one for displayed ranks.

* `words.npz`, `switch.npz`, `cause.npz` hold 676, 1,868 and 518 sites. The first includes 150 low-mark controls matched on predecessor, input and favorite. The last includes 228 plus 290. Use `d,t` as panel-local document and position. `current` is input ID and `ref` the original favorite. `F` is the high group, `score45` the four-gate score by arm and `mark` the independent selection score. Use `arms` for treatment order. `end_ids`, `end_val` and `end_gold` are [site, treatment, finish, candidate] with log probabilities in the last two fields. Gold tracks the reference. Finishes 0 and 1 are intact and restricted. In `switch`, finish 2 offers rival late values, valid where `has` is true. `covered` means the H49 replacement succeeded. `screen.npz` keeps all 204 × 512 unedited eligibility inputs as scalar measurements or Boolean indicators.
* `kl.npz` links by `row` into `words`. Probability arrays here are probabilities, not logs. KL order follows `names` (AC, AB, CD, BD, AD, CA). `tv` compares A and C.
* `trade.npz` contains 518 original sites plus B37.125, mapped by `index` to `switch` (−1 for the extra site). `the[:5]` indexes the five illustrations. `path` contains 56 ordered transfers among eight examples. `path_ids` and `path_logp` use [transfer, H minus 29, native/pair, intact/restricted, top list or source/destination]. In both `words` and `trade`, `pair` indexes H57 [source,destination] rows and `exchange_ids` holds the full-attention winners in slot zero, indexed by `traded` or `arms` respectively.
* `messages.npz` has normalized 256-element donor vectors for each head, in rating/hotel order, and the 12 fixed gate offsets. `donors.npz` keeps 1,252 exploratory sources and 11 fixed receivers. Append a receiver index to field names. `early0` labels rows for `cut0` (fixed-weight log probability of the original answer), `lens0` (top ID), `z0` (four-gate score). `full0` labels rows for `target0` (log probability), `top0`, `lp0`. Columns are donor IDs. `own` points to each receiver's real predecessor. On receiver 0, supplying hotel values late alone gives `property` 95.27%. Supplying them early too restores `South` to 99.27%.
* `pirates.npz` preserves original `advance` and `notice` labels and fixed-weight results for row 13. Compare `native` vs `unit3` in advance and `m/pair/v` vs `m/pair/k` in notice. The later replays use `variants` and `finish` for `end_gold` log probabilities. `fixed` keeps the neuron denominator fixed, `off` recomputes it. `activations.npz` stores the dense gate, up, product and signed H15 SD-scaled write (`g,u,h,w`, Norm53 excluded from magnitude). `tokens` labels the top 40 positive products excluding BOS.
* [Export script](../reference/switch/export.py) describes the transformation of the research archives listed with their SHA-256 hashes in `inputs.json`. Raw research captures and the 204 texts are external. The files here support reanalysis, not reconstruction of every model input.

## Optional model rerun

Use the [pinned starter](https://huggingface.co/datasets/CalebBriggs/gemma-4-31b-free-tokens/tree/261ebd98da1d806ba1339067f136d2c3ca54842f) and its documented dependencies. Set `STARTER` to its local directory including the two positions archives, calibration, masks, fit and Python files. Set `MODEL` to [Gemma 4 31B base](https://huggingface.co/google/gemma-4-31B/tree/5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89). This independent CPU implementation streams the 60 blocks. It requires a POSIX environment and checks available memory. Only the input match was checked during packaging. Compare fresh and archived probabilities, allowing for precision and the original rounded intermediate states.

```sh
python reference/switch/retest.py --starter "$STARTER"
python reference/switch/retest.py --starter "$STARTER" --model "$MODEL" --source 0 --destination 3 --depth 57
```

Use equal indices for a home test, or vary depth from 29 through 57. The five indices 0–4 follow the order under “Does the answer travel?” above.
