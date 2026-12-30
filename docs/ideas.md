# How a position can have time for something else

In a fashion article headed “Best shows from MMFW SS17”, Gemma reaches this point.

> Want to stay up-

The next piece is almost certainly `to`. There is still considerable uncertainty about the city the writer will mention a few words later. At this point the model can already see the headline. It has enough context to work on the city, even though it hasn't seen the sentence ask for one.

A useful way to read a transformer is to keep two questions in mind at once. **What would be valuable to compute here? What has to come out here?** They can have very different answers.

## The hyphen and its two neighbors

In Gemma 4 31B base, H57 is the state entering block 57. Three attention and MLP blocks remain. Read the state through the model's final vocabulary directions at that point, then compare it with the actual output.

| Position in the phrase | First reading at H57 | Actual favorite | Probability |
|---|---|---|---:|
| First hyphen | Milan | `to` | 99.70% |
| `to` | MM | `-` | 99.51% |
| Second hyphen | Spring | `date` | 98.02% |

The three readings make sense together in a story about Milan Men's Fashion Week, Spring/Summer 2017. A vocabulary projection can make a coincidence look meaningful. Here the two sides of the hyphen's apparent job also show up in the behavior of **other positions**.

- Look **left**. If the first hyphen can't see `up` in the last three blocks, the probability of `to` falls from 99.70% to 0.27%.
- Look **right**. The article continues “with the latest and greatest from”. When `from` can't see that hyphen in the last three blocks, the probability of Milan falls from 52.63% to 39.43%. Both numbers here use a mask before the softmax. A [different way to remove the contribution](cases.md#milan) gives 33.33%.

The first result gives a reason the position might have capacity to spare. The second gives a reason to care what it does with it. Each alone would leave half of the story open.

## How could it know early enough?

A position can attend to earlier positions at the **same depth**. The hyphen at block 26 has no access to what `up` will have worked out by block 57. Yet if it spends the middle of the network on the city, it may have passed up much of the opportunity to work on the phrase.

This is the intuition behind “trust” or a “promise”. A cue that a completion will be available could be useful long before the completion itself is available. An earlier position could recognize a familiar construction, and a later one could use that recognition to decide how to spend the next several layers. Both positions could also recognize the construction from shared context. The words *trust* and *promise* name a proposed relationship between the computations. They leave open what is encoded in each attention head.

There is a particularly revealing separation in [the two book titles](titles.md). Gemma has read *Pride and Politics*. At the second `and`, give just that position the keys and values it would have seen at the first title's ending had that word been `Prejudice`. In blocks 57–59 the real text becomes available again.

| Earlier ending visible to this reader through block 56 | H57 first reading | P(Politics) | P(Politics) with late access restricted |
|---|---|---:|---:|
| Politics | politics | 99.09% | 99.46% |
| Prejudice | Jane | 98.29% | 0.0056% |

The misleading cue makes the reader much more dependent on the real text when it finishes. It can still get the unfamiliar ending right. This helps explain why a large change in strategy could be almost invisible in the final distribution. Both strategies have access to enough information when the model runs normally.

## How much of an answer travels with a position?

The word `the` is useful because its spelling can be held constant across unrelated passages. Consider two of the actual positions.

| Source | Text up through the position | Next piece |
|---|---|---|
| B:64:88 | Because time is of **the** | essence |
| B:129:13 | Close Encounters of **the** | Third |

There are two distinct changes in this story. First, the *early edit* changes just two value contributions that the timeshare `the` receives from `of`, in query heads 26.3 and 28.13. The replacement values come from `of` in “300 meters of the property”. The hotel has neither answer. In the timeshare text, P(essence) goes from 99.78% to 99.85%.

The *transplant* copies the entire residual stream at that `the` into the film passage at a chosen depth. The film passage keeps all its earlier positions. Those positions continue to be available to the transplanted state.

| State moved into the film passage | P(Third) with full attention | P(essence) with full attention |
|---|---:|---:|
| Unedited at H57 | 96.99% | <0.01% |
| Early edit, move at H29 | 98.46% | <0.01% |
| Early edit, move at H40 | 98.67% | <0.01% |
| Early edit, move at H45 | 4.04% | 69.73% |
| Early edit, move at H57 | <0.01% | 99.62% |

The H29 result is easy to misread. Perhaps the early edit simply wore off and the position asked the film passage for the answer at the end. The saved run with late access restricted is informative here. At H29, the edited transplant still gives `Third` **97.93%**. Moving the unedited state at the same depth gives it **3.05%** under the same restriction.

So by H29 something that helps the position solve its own problem travels with it. *Which problem it solves* can still depend on where it spends the following layers. That distinction is lost if we ask only when the answer first becomes decodable. The [full depth records](switch.md#does-the-answer-travel) include the intervening depths, other directions of transfer and a much broader set of H57 exchanges.

## What a position can give up

The residual stream carries the identity of the current token alongside information assembled from context. A small group of 165 coordinates called C2 carries a good deal of that identity in this checkpoint. It is one part of a larger group called Quiet, named for how little many later layers write there. Early states can already contain context.

That organization lets us ask a more precise question about the timeshare `the`. At H49 replace its state with an average over likely free positions in other passages. Give it back just its own C2 coordinates from H2, adjusted to the H49 scale. The model still predicts `essence` with 99.80% probability. Whatever makes this particular `the` different from the one in the film, almost all of its individual state at H49 can be lost without spoiling its own answer in its home passage.

The **earlier positions are still there**. This is why replacing a single position and deleting the prefix have such different meanings. On a [larger sample](populations.md#replacing-one-state), some ordinary positions tolerate the replacement, some tolerate being cut off at the end, and some tolerate either change separately yet fail when both happen together. An intervention can change which route is being used.

## Where the extra work goes

If every easy position worked on the most obvious passage detail, the model might end up with five copies of Milan. In the fashion article, disrupting the first hyphen early enough makes `to` lead with Milan instead. Keep showing `to` the original hyphen and the second hyphen leads with Milan. This is a reason to suspect that the information available from neighbors influences which details each position develops.

The [eight synthetic positions](cases.md#eight-synthetic-positions) make one part of that intuition concrete. They begin with identical states. Even identical states can receive different mixtures of the passage and their neighbors because of causal order and position. In the negative-head condition, keeping the earlier slots but giving each reader its own keys and values there yields 3.70 distinct leading pieces on average. The actual neighbors give 7.25. Their evolving content matters for the diversity of readings. Counting different vocabulary pieces still leaves open how many useful jobs those readings represent.

The strongest connection back to the original passage comes from [following the timeshare position through the rest of its article](later.md). Its H57 reading starts with ` resc`. It is possible to leave `essence` almost untouched and selectively make words about cancellation harder to predict hundreds of tokens later.

## Why the label covers several behaviors

In a game review, `ever` in “I have loved Batman ever” leads with `Rock` at H57, plausibly related to Rocksteady. The output is `since`. Even after restricting late attention it still gives `since` 99.91%. In the volunteer article an apostrophe leads with `gold` yet gives `s` 99.22% under the same restriction. Both have high scores on the [four-gate reading](readers.md). The timeshare `the` has a similarly high score and loses its answer almost completely.

There are several ways a next token can require little work. It might be recoverable from the current token, supplied by a neighbor, or already sufficiently constrained by earlier computation. A position can also carry something useful that never becomes its strongest vocabulary reading. This is why the archive keeps the state readings, the sensitivity to earlier words, and the effects on later readers separately. The [position index](positions.md) connects them.
