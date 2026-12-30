# Free positions in Gemma 4 31B base

A position can predict the same next token in two different ways. To see the difference, keep the text fixed and change what the position receives from its predecessor through heads 26.3 and 28.13. Then ask what survives when its access to earlier text is restricted in the last three blocks.

In one independent screen, the edit preserves the leading prediction at all 526 selected positions. Of 312 that originally lose the winner under the late restriction, 149 recover it. Among those, 128 give it over 90% probability. Some of the other recoveries are weak. This repository includes the failures and the individual measurements.

## Start here

The saved-data checks need Python 3.12 and NumPy. They run offline on CPU. Use the standard interpreter without optimization so the assertions run.

```sh
python -m pip install numpy
python scripts/verify.py
```

| Question | Run from the repository root | Interpretation and source |
|---|---|---|
| How do we choose likely free positions? What if we drop H57 rank? | `python scripts/populations.py --high 3` | [Definitions, C2 and circularity](docs/populations.md) |
| What changes across H57, H58 and H59? Why does the median move? | `python scripts/populations.py` | [Rank curves and 380-window holdout](docs/populations.md#the-confidence-curves) |
| How were the four gates found? What survives ablation? | `python scripts/readers.py` | [Probe and intervention](docs/readers.md) |
| Does the J-lens depend on the fit, source support or gain? | `python scripts/readers.py` | [Reader comparisons](docs/readers.md#three-different-readings) |
| How does the switch generalize? Can a position take its answer to a different text? | `python scripts/switch.py --tokens --depths` | [Switch, transplants, Pirates and reverse edits](docs/switch.md) |
| Why do the Milan results differ? Does the synthetic experiment need evolving values? Does Atlanta matter? | `python scripts/cases.py` | [Case studies and controls](docs/cases.md) |
| Do familiar and invented titles become free at different rates when repeated? | `python scripts/titles.py` | [Pride and Politics controls](docs/titles.md) |
| Can I rerun the model, score my own states or find the original J matrices? | [Reproduction instructions](docs/replay.md) | [Public companion assets](https://huggingface.co/datasets/CalebBriggs/gemma-4-31b-free-tokens) |

## What this archive supports

- Recompute selections, rates, medians, KL summaries and many controls from the included arrays. [Data index](docs/arrays.md) lists every file and array shape. [Agent guide](AGENTS.md) explains how to trace a claim or test a follow-up.
- Inspect the exact arithmetic for head replacement, late masks and local attribution in [method excerpts](reference). The original scripts depend on additional captures. The excerpts are for inspection.
- Use the four-gate score on new residual streams and replay selected model interventions with separate local weights and the pinned companion dataset. The weights, full text collections, original workspace, private notes and complete decoder traces are outside this repository.

The evidence concerns one base checkpoint. H57 is the **input** to block 57, three blocks before H60. A lens ranks vocabulary tokens at an intermediate state. A model prediction comes from the full output. “Success” can mean a retained winner, a probability tolerance or a small distributional change. The command and data behind each comparison specify which.

The public companion contains an earlier, differently screened set of positions. Its lists cannot be substituted for the cohorts here.
