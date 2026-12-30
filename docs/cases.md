# Local interventions and synthetic positions

Run `python scripts/cases.py` to reconstruct the comparisons and read the alternatives.

## Milan

The 40-token prefix through “from” and each position’s readings appear in [milan.json](../data/milan/milan.json). Position 29 is “ up”, 30 the first hyphen, 31 “to”, 32 the second hyphen, 33 “date”, 39 “ from”. At H57, 30–32 lead with Milan, MM and Spring respectively. Position 33 leads with “ on”.

- Fixed clean probabilities with 30→39 values omitted in blocks 57–59 reduce Milan from 52.633% to 33.334%. Recomputing later weights gives 34.894%. Masking the edge before softmax gives 39.429%. Use [fixed](../data/milan/cross-fixed.json) versus [live](../data/milan/cross.json). `movement.prob` is in percent and starts with the uncensored probability for that condition. The cross files store fractions.
- In the movement series, prevent the first hyphen from seeing “up” in blocks 0–35. The first H57 Milan reading moves to “to”, with Milan at 50.67% at “from”. Let “to” continue seeing the original hyphen and the second hyphen leads with Milan (48.03%). Hide the change from both and Milan falls to 36.67%. Single passage and exploratory. A strong internal reading alone cannot identify the sole source.
- [Visibility](../data/milan/visibility.json) varies only the last three blocks, by query. Every query retains BOS and self. A means tokens 1–28 inclusive, U is 29, H is 30 and T is 31. Each row reports the **last** listed query. To reconstruct all three probabilities take the three successive prefixes of the condition tuple. `U,UH,UHT` means “only up before the hyphens”. `U,U,U` removes the local connections as well. In `U,H,T` and `U,UH,T` the second hyphen sees exactly the same sources, yet adding the up→to edge changes its “date” probability from 11.83% to 98.13%. This comparison omits the first text token. [Methods](../reference/milan.md).

## Eight synthetic positions

Append eight identical copies of one state at H25 after a real prefix. The state is the mean H25 over 342 positions scoring at least 3 at H45 in the first 96 stored C windows. The selection uses neither H57 rank nor the test outcome. Positions have distinct RoPE indices. The 40 prefix endings include repeated contexts and are not 40 independent documents.

Each cut archive has positive IDs [prefix, template, condition, 8 copies, top 15], `blind` flags [block, condition, head], and `mean_mass` on earlier copies excluding the first query [block offset from 20, prefix, template, condition, head]. Context files store ordered labels. Before the template start there is no active query. The alone arm additionally masks all earlier copies. The full prefix and self stay visible. Read out directly at H57.

For cut3, onlyneg admits heads with negative weighted OV alignment, onlypos admits nonnegative heads. The coefficient is the flattened cosine of output and transposed value matrices on non-Norm dimensions with learned gains and source/destination coordinate SD corrections. Grouped-query heads share a value map. A positive or negative coefficient does not force the contribution's sign in every example. [Code](../reference/delta.md).

Count distinct individually decoded leaders among eight after stripping outer whitespace and lowercasing. The H25 means for none, all, nonnegative and negative heads are 1.80, 7.05, 2.025 and 7.25. The ordinary-template control starts at H20. Compare with the H20 high-score template for matched depths. `cut` varies strong copying/subtracting heads and a randomized neutral control. `cut2` restricts the intervention by depth.

In [the K/V controls](../data/delta/summary.json), only negative heads see earlier copies. For each recipient, substitute its own key rotated to the source location, its own value or both. The mean count is 7.25 normally, 4.30 using own V, 3.70 using own K and V, 6.95 using own K, 1.80 masked. Competition for attention can create initial differences before any earlier state carries different content. Real V recovers much more diversity. Only 20.6% of leaders match the normal raw ID in the own-K arm, including the invariant first position. Distinct leaders need not represent distinct semantic tasks. The cosine series uses coordinate-SD-standardized states excluding Norm53. That summary uses source activations omitted from the release.

## Apostrophes

B42 positions 14, 74 and 113 all predict “s”. [tokens.json](../data/apostrophes/tokens.json) is indexed by position, then stage, then top-six rank. The four intermediate stages use blocks 26–32, 33–40, 41–48 and 49–56 inclusive. Combine copying heads with coefficient above 0.3, project through the Jacobian at each block output, scale by the median reader magnitude and average within each band. Subtract this passage's band mean over positions 8 onward. The fifth stage is direct H57. [Code](../reference/apostrophes.md).

The city edit replaces the first Atlanta at token 33, evaluating only through the third apostrophe. The omission arm also removes “ in” and realigns offsets. In `cities.npz`, use `names`, `at`, `answer`, `p`. Intermediate `readouts` and one-based `rank` cover selected vocabulary IDs, taking the first token of each space-prefixed name. `leaders` retains the full vocabulary's top 12 IDs. All three next tokens remain the same. The first apostrophe's direct H57 scores are exactly invariant.

For each of 32 prespecified college prefixes, rank the 16 city substitutions by that token’s H57 score at the second apostrophe. The associated city wins 21/32 times. Only 5/32 are in the top six vocabulary tokens at their associated city. The [NCES directory](https://nces.ed.gov/ipeds/datacenter/data/HD2023.zip) screen gives 70/110 and 6/110. These city-sensitive readings support a geographic influence. They do not establish correct school identification or causal use of the “gold” reading later. The case was selected after inspecting the initial article.
