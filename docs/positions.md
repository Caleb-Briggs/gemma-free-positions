# Finding the same position across measurements

A position is a particular occurrence of a token in a passage. It has a stable address here even when the studies containing it were run at different times. The position's **input** is the token already seen. Its **favorite** is the next token Gemma predicts with the highest probability. The printed continuation may differ.

[sites.csv](../data/positions/sites.csv) is a flat index. It can be read directly. [positions.py](../scripts/positions.py) handles missing fields, token labels and array offsets using the Python standard library and NumPy. All indices except displayed ranks start at zero. The beginning-of-sequence token occupies position 0.

| Position key | Local context through that input | Output favorite | First direct H57 reading |
|---|---|---|---|
| B:24:46 | I have loved Batman **ever** | since | Rock |
| B:37:125 | Pirates of **the** | Caribbean | Silicon |
| B:42:14 | first President**’** | s | TCU |
| B:42:74 | second President**'** | s | Sew |
| B:42:113 | council**’** | s | gold |
| B:64:88 | Because time is of **the** | essence | resc |
| B:129:13 | Close Encounters of **the** | Third | Фран |

The first direct reading can be a token fragment. The table trims spaces. The data retain capitalization, leading spaces and token IDs. A string that looks the same on the page can correspond to more than one ID.

## The tables behind one key

```sh
python scripts/positions.py B:64:88 B:24:46
```

For the timeshare `the`, the index gives row **1615** in restart, **921** in switch, **240** in both cause and trade, **0** in later and **806** in joint. A blank cell means the position has no row in that study. Zero is a valid row. For example, these are the data accesses behind the timeshare figures.

```python
from scripts.positions import DATA, describe, rows
from scripts.later import load, runs
import numpy as np

sites = {item["site"]: item for item in rows()}
s = sites["B:64:88"]
print(describe(s))
with np.load(DATA / "cohort/restart.npz", allow_pickle=False) as a:
    print(a["names"], a["kl"][s["restart"]])

later = runs(load(), s["later"])
print(later["arm"])
print(later["p"][later["reader"] == 561])  # predicts printed token 562
```

## Which positions are included?

**B** covers all 18,432 positions in the 144 original 128-token windows, including unclassified, low-confidence and boundary positions. The window number is the **combined panel row**. For rows 0–47 it is also the original archive window number. Rows 48–143 are archive windows 1000–1095. For example, B:64:88 means archive window 1016, row 16 in the second starter file. It always means row 64 in [panels.npz](../data/cohort/panels.npz).

**W** covers all 676 positions with intervention records in the 204-window genre study. There are 526 high-mark sites and 150 comparison sites. [screen.npz](../data/switch/screen.npz) has the eligibility inputs for all 204 × 512 locations. B and W window numbers are local to each panel. The 76- and 380-window [confidence studies](populations.md#the-confidence-curves) have their own article and token columns. Synthetic sequences and edited titles have separate indices.

## Shared fields

| Columns | Meaning |
|---|---|
| `panel,doc,pos` | Components of the key. B fields are addressed as `panels[field][doc,pos]`. |
| `input_id,favorite_id,p` | Current input where already released in intervention arrays, native favorite and its probability as a fraction. A missing input can often be filled from the [public starter](replay.md#public-files-for-a-deeper-check). |
| `first57_id,rank57` | Direct H57 leader and one-based rank of the final favorite. The B table uses the original population read. The W table uses the unedited replay. |
| `z45` | Four-gate H45 score in SD. Original score for B, unedited replay for W. |
| `class_b,idle_b` | Historical B label and similarity to a resting state. F and O are described in the [population guide](populations.md). U has probability below .5 and score below 1 inside the same nonresting window. A dash marks the remaining positions. The stored F tag does not impose a confidence threshold. |
| `genre,mark417,screen_high` | W genre, original 417-coordinate marker and membership in the high screen (1) or matched comparison (0). The marker has a different scale from the four-gate score. |

The source arrays preserve their native precision. Replaying the decoder can change the order of close logits. Ranks from different replays can therefore differ at the same position. The shared index carries the named reference value for each panel. A rank saved as the number of tokens **above** the favorite in a switch file still needs one added for display.

## Row pointers

| Columns | Archive | Row is a… |
|---|---|---|
| `restart` | [cohort/restart](../data/cohort/restart.npz) | recipient of state replacements and attention masks |
| `four`, `joint` | [gates/four-test](../data/gates/four-test.npz), [gates/joint](../data/gates/joint.npz) | site in the H45 or H52 gate interventions |
| `switch`, `cause`, `trade` | [switch](../data/switch/switch.npz), [cause](../data/switch/cause.npz), [trade](../data/switch/trade.npz) | site in each original-panel replay |
| `later` | [later/readers](../data/later/readers.npz) | source with a separate range of downstream readers |
| `words`, `kl` | [switch/words](../data/switch/words.npz), [switch/kl](../data/switch/kl.npz) | genre-study site, with a separate replay for full-vocabulary KL |

Transfer arrays have a pair axis. The two entries of each `trade.path`, `trade.pair` or `words.pair` row refer to **site rows within that same file**, source first. The order matters. [Switch documentation](switch.md#data-map) describes the additional axes. In [later/readers](later.md#coverage-and-provenance) each source has different available arms and a different number of later readers.

## Readings

[pieces.json](../data/positions/pieces.json) maps the relevant token IDs to individually decoded strings. It covers the position index, direct and J rankings below, and the principal output lists of the linked experiments. The tokenizer is still needed to recover continuous passage text.

[jlens.npz](../data/positions/jlens.npz) preserves both ordered, unfiltered top-six J-lens lists at every position of the **first 48** B windows. The arrays `jlens45` and `jlens57` use the FineWeb200 fit, subtract the mean at that depth over this panel, omit Norm53 at the source and include final gain. These are the lists from [positions48.npz](https://huggingface.co/datasets/CalebBriggs/gemma-4-31b-free-tokens/blob/261ebd98da1d806ba1339067f136d2c3ca54842f/positions48.npz). The direct H57 list in `panels.npz` covers all 144 windows. The apostrophe [band readings](cases.md#apostrophes) instead summarize what copying heads could send.

The [index builder](../tools/export_positions.py) records the field sources. Running `python scripts/positions.py` with no keys verifies every row link against its source data.
