# What the first “the” does for the second

> Because time is of **the** essence when rescinding a timeshare purchase …
>
> … cancel your timeshare contract after **the** rescission period …

At the first `the`, the next word is almost forced. The state at H57 reads most strongly as ` resc`, a token at the beginning of both *rescinding* and *rescission*. The second `the` is 473 positions later. Its target, the printed ` resc`, is 474 positions from the first `the`.

The same early two-head edit that makes the first position [take its answer into another text](ideas.md#how-much-of-an-answer-travels-with-a-position) lets us see what is lost at home. Every version below sees the identical printed article. Every later position can attend normally.

| Run | First H57 reading | P(essence) here | P(resc) after the later “the” |
|---|---|---:|---:|
| Original | resc | 99.78% | 49.12% |
| First position receives the hotel values | essence | 99.85% | 45.81% |
| Copy just its edited H57 state into the original run | essence | 99.85% | 42.82% |
| Restore just its original H57 state in the edited run | resc | 99.78% | 49.87% |

Why do the last two rows differ from the first two? Between blocks 26 and 56, other positions have had time to take information from the first `the`. Replacing one state at H57 leaves that history everywhere else intact. For this word the effect of changing just the state is larger than the effect of letting the entire article adapt. Those effects need not add.

At the later reader, head 57.25 puts 32.54% of its attention on the first `the` in the original run, 0.03% after the early edit and 32.67% after restoration. That head was picked for its large original weight. Restoring a full state changes what **every** head can find and receive there.

## A pattern across the continuation

The original H57 state at the first `the` was also replaced in turn by four unedited occurrences of the same token from unrelated texts in the five-passage set. All four replacements keep P(essence) above 99.5%. Of the 502 following predictions, all four produce the same four largest increases in loss on the printed text, in the same order.

| Printed offset | Piece | Context |
|---:|---|---|
| 91 | ` resc` | when **resc**inding |
| 562 | ` resc` | the **resc**ission period |
| 104 | ` cancellation` | correct **cancellation** procedures |
| 350 | ` rescind` | to **rescind** (cancel) |

This is evidence that something specific to this article was useful to later positions. They may use information about the topic, a forecast, or a feature that helps locate other evidence. These observations do not uniquely identify what the first position represents.

Two other articles give a useful contrast. The reverse edit changes the H57 reading at `and` in “arts and” from `crafts` to `cake`, and at `and` in “terms and” from `conditions` to `Focus`. The largest improvements in printed-token loss in the respective continuations are on `cake` and ` Focus`. Their probabilities rise from 8.93% to 9.72% and from 15.90% to 19.29%. **Total loss on the remaining text rises in both articles.** A local benefit and the overall value of an edit are different quantities.

## Coverage and provenance

These are selected examples. The source set comprises five occurrences of `the`, two of `and` and two neighboring positions in the same articles. Three of the five articles with `the` had already been examined for later effects. The original five reader locations of interest are retained in `focus`. There are nine runs on seven documents, with overlapping continuations. The 5,867 predictions beyond the source count measurements, including that overlap. The model follows the printed text for at most 1,024 tokens. No generated continuation enters the context.

[readers.npz](../data/later/readers.npz) contains the original probabilities in log space, winner IDs, full-vocabulary KL and all three late blocks of attention to the source. [labels.json](../data/later/labels.json) holds the archive checksum and selected printed piece labels, keyed by source row and printed offset. Labels cover the four largest increases and decreases in printed loss per intervention and the five earlier readers. Probability data cover **all** rows. The [exporter](../tools/export_later.py) excludes full article sequences and residual vectors.

| Field | Interpretation |
|---|---|
| `d,t` | B window and source position. `row` links to cause.npz. `ref` is the source's original favorite, also the printed token in these examples. |
| `arms,active,other` | Use only the first `active[j]` columns of source j. Other columns are zero padding. `other[j,k]` identifies the source of an unedited H57 transplant, or −1. |
| `held_ids,held_rank,lens` | Original, pair and fixed H57 states. First 30 direct vocabulary IDs, number strictly above the reference, and first six decoded pieces. |
| `offset,written,winner,kl` | Rows from `offset[j]` up to but excluding `offset[j+1]`. First row is the source. Each row predicts the following printed token. Natural log probability, top ID and KL from original to edited in millinats. |
| `att0` through `att8` | Block offset from 57 × active arm × query head × reader offset from source. Each entry is attention on the source. |
| `focus` | Pairs of source row and absolute reader position, before adding one for the printed token. |

`real` is unedited. `pair` uses the [two value substitutions](switch.md#what-changes), hotel for the seven high-group positions and rating for the two ordinary positions. `fixed` applies the separate gate offsets in blocks 29–40, with sign chosen by group. `late.*` puts the changed H57 source into the original run. `back.*` does the reverse. `other*` uses the original H57 source from another passage.

[The reader](../scripts/later.py) handles the ragged axes. `python scripts/later.py B:64:88 --target 562` displays the first table's downstream measurement with every saved variation. Printed loss change is $1000(\log p_{\rm original}(w) - \log p_{\rm edited}(w))$ for the actual piece $w$. Positive means worse. KL measures the whole distribution and is unsigned.
