# Working with the free-position archive

The point of this project is to understand how Gemma organizes computation across a passage. A word can be easy to predict while its position is doing something quite specific for a later reader. The term “free” is an interpretation of that opportunity. Different studies saw different aspects of it.

[The conceptual account](docs/ideas.md) connects the observations. [The first and second “the”](docs/later.md) follows a single position through an article, including what changes when the original state is put back. The accounts are starting points for understanding the evidence. Readers may have other interpretations.

## Following a position

The primary key is a token occurrence in a particular window. Its input, its actual next-token prediction, its intermediate vocabulary readings, and its effects on other positions are distinct observations. Keep enough of the natural passage in view to make sense of the reader and what it has seen.

- [sites.csv](data/positions/sites.csv) maps sites to rows across nine archives. [Field guide](docs/positions.md) and [Python access](scripts/positions.py) cover typing, lookups, indexing and missing measurements. The original numerical arrays are the source for analysis.
- The B and W namespaces are separate. So are the discovery and held-out confidence panels. The second B panel has a different numbering in the [public companion](docs/replay.md). Position zero is BOS. A reader at position t predicts the printed piece at t+1.
- In [later outcomes](docs/later.md), each source has its own range of readers and valid interventions. The first row concerns its own prediction. Use `scripts.later.runs` for an unpadded view. The printed article is fixed across conditions.
- [The data index](docs/arrays.md) gives fields and dimensions. `np.load(path, allow_pickle=False)` opens the arrays. The saved-data readers need only NumPy. [Model replay](docs/replay.md) is separate and requires other assets.

## Interpreting a saved result

When answering a conceptual question, explain what problem the position faces and what the measurement lets us infer about it. If an example has both an appealing reading and a measured effect, say how the two are related. It is useful to show where the explanation stops working. When answering a numerical question, give the relevant population, quantity, source file and fields. Distinguish archived results from new calculations and conjectures.

- [Selection and C2](docs/populations.md) explains how the groups were formed. The high-score and H57-rank criteria differ across studies. Preserve historical labels. A large H57 rank is part of one selection, while the H49 replacement result comes from an intervention.
- [Readers](docs/readers.md) distinguishes direct, Jacobian and copying-head readings. Keep fragments, punctuation and whitespace in the main ranking. Readings can suggest what a state carries. A specific recipient's reliance on that information requires separate evidence.
- [Interventions](docs/switch.md) describes the changes to early head values, whole states and later access to previous words. Fixing attention weights when removing values and masking before softmax give different answers. The model's top choice, its probability for a designated token, and full-vocabulary KL in millinats also answer different questions.
- Transfers reuse sources and destinations. A count of ordered pairs can differ substantially from one vote per source. Windows overlap across some of the analyses. Use the sharing structure when describing uncertainty.
- Preserve the underlying observations, including ambiguous positions and failed edits. The archive stores the full-vocabulary KL where available. A saved top-k list cannot reconstruct it.

The archive can be checked with `python scripts/verify.py`. Export tools need the original research tree. They are unnecessary for working with the published measurements. Keep external weights, full texts, credentials and temporary captures outside version control.
