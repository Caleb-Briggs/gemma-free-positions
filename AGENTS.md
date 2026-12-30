# Answering questions about this archive

Read [README](README.md) for the map. Start with the experiment and file that generate the number. Report the denominator, the selection and what a successful outcome measures. Return the file, fields, command and any new filters so the next person can check the result.

1. Inspect [the schema](docs/arrays.md) or `np.load(path, allow_pickle=False).files`. Use [the population guide](docs/populations.md) for selection, [the switch guide](docs/switch.md) for the intervention arms and [the reader guide](docs/readers.md) for lens conventions.
2. Run the closest analysis and verify its archived result before modifying it. Scripts resolve paths from their own locations. A shell at the root can import them with `PYTHONPATH=scripts`. For a novel comparison, write a new small script or print an inline analysis. Keep archived data and original labels unchanged.
3. When a conclusion rests on a high-scoring position, repeat the analysis with score alone, an outcome-independent comparison group or an appropriate control if possible. Say whether a contrast was chosen after seeing results. Preserve ambiguous and contrary cases. A held-out dataset helps with overfitting but cannot resolve a definition that measures the mechanism in question.
4. Before joining two tables, check the document ID namespace and token offsets. The 48+96 B windows, 76 C discovery windows, 380 held-out windows and 204 genre windows are separate panels. Position indices include BOS at 0. The same input predicts the next token. A top prediction need not match the printed text.
5. Count positions for local effects. For transfers, give both pair-weighted and source-weighted results when possible. Pairs reuse sources and recipients. For uncertainty, resample whole passages or groups of related prefixes. Report overlapping cohorts and sensitivity to outcomes with small denominators.
6. Read the complete set of conditions for a case before inferring a mechanism. Retain token fragments, whitespace, punctuation and multilingual readings. Distinguish direct, Jacobian and copying-head readings. Never infer downstream use from a large reading alone. Avoid reconstructing a full KL divergence from a truncated top-k array. Use the stored full-vocabulary KL values.
7. Model replays are optional. [Reproduction](docs/replay.md) lists local assets. Keep downloaded weights and large captures outside Git. The archive exporters expect a separate research tree. They are unnecessary for normal analysis.

## A first follow-up

Which ordinary cases retained the same answer after the H49 intervention? This snippet identifies the 290 with early C2. All controls below refer to one position at a time.

```python
import numpy as np
a = np.load("data/cohort/panels.npz")
b = np.load("data/cohort/restart.npz")
idx = b["doc"], b["pos"]
ordinary = (a["cls"][idx] == "O") & (a["p"][idx] >= 0.90)
arm = list(b["names"]).index("F:C2@2")
p = np.exp(b["lp"][:, :, 0])
won = b["ids"][:, arm, 0] == b["ids"][:, 0, 0]
rows = ordinary & won & (abs(p[:, arm] - p[:, 0]) < .05)
print(rows.sum(), np.unique(b["doc"][rows]).size)
print(np.column_stack([b["doc"][rows], b["pos"][rows]])[:10])
```

For the paired late-cut controls use `F:C2`, which retains C2 from **H49** and gives 295 successes. [The distinction is consequential](docs/populations.md).
