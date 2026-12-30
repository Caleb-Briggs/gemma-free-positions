# Free positions in Gemma 4 31B base

In a fashion article, the first hyphen in `up-to-date` predicts `to` with 99.7% confidence. Three blocks before the end, its strongest vocabulary reading is **Milan**. Later, when the article reaches “the latest and greatest from”, preventing that position from reading the hyphen makes Milan much less likely.

Why would a hyphen be working on a city? The position already has the headline in view. And if `up` can supply the rest of a familiar phrase, the hyphen may have time to work out something the article will need later.

A **free position** is the proposed role of a position with that opportunity. How much work it does on its own prediction, what else it represents and whether anyone uses that work are distinct questions. The interesting cases are often the ones where the answers come apart.

**[How a position can have time for something else](docs/ideas.md)** follows the reasoning through real passages, from what the hyphen can see to why an early signal might matter before a finished answer exists.

**[What the first “the” does for the second](docs/later.md)** follows a single position through a timeshare article. Two versions of it predict `essence` almost identically. They differ in what they contribute to a word 474 tokens away.

## Working with the observations

The [position index](docs/positions.md) connects the same occurrence of a token across studies. It includes the saved [measurements and row numbers](data/positions/sites.csv), [token labels](data/positions/pieces.json) and [J-lens readings](data/positions/jlens.npz). [All data fields and dimensions](docs/arrays.md) and [notes for agents](AGENTS.md) are available separately.

| Subject | Background and interpretation | Saved-data reader |
|---|---|---|
| Positions in context | [Keys and linked observations](docs/positions.md) | `python scripts/positions.py B:64:88 B:42:113` |
| Effects on later positions | [What survives in the rest of a passage](docs/later.md) | `python scripts/later.py` |
| Keeping token identity while replacing earlier work | [Quiet, C2 and the H49 results](docs/populations.md) | `python scripts/populations.py` |
| Looking inside a position | [The four gates, direct lens and J-lens](docs/readers.md) | `python scripts/readers.py` |
| Changing how an answer is reached | [Early messages, transplants and transfer across texts](docs/switch.md) | `python scripts/switch.py` |
| Neighbors and passage details | [Milan, synthetic positions and the college readings](docs/cases.md) | `python scripts/cases.py` |
| Familiarity | [Repeated and changed book titles](docs/titles.md) | `python scripts/titles.py` |

## Running the archive

Python 3.12 and NumPy suffice for the included observations. The checks run offline on CPU after installation.

```sh
python -m pip install -r requirements.txt
python scripts/verify.py
```

The archive contains individual results, including weak effects and failures, [method excerpts](reference) and scripts for recomputing the summaries. The [reproduction guide](docs/replay.md) explains which analyses can use local model weights, where the [public companion data](https://huggingface.co/datasets/CalebBriggs/gemma-4-31b-free-tokens) fit in, and what remains outside this repository. The companion's earlier position lists use a different screen.

All measurements concern one base checkpoint. H57 means the state entering block 57 of 60, with blocks 57–59 still to run. Vocabulary readings of that state and final model predictions are separate fields.
