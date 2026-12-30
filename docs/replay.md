# Reproduction and scope

## With only this repository

Use a clean Python environment and `python -m pip install -r requirements.txt`. Run `python scripts/verify.py`. It checks SHA-256 and runs each analysis in a new interpreter. The printed analyses can be run separately for every row of the tables. See [data shapes](arrays.md). The numerical checks use NumPy only. No pickle or network access is required.

## Public files for a deeper check

The [companion release](https://huggingface.co/datasets/CalebBriggs/gemma-4-31b-free-tokens/tree/261ebd98da1d806ba1339067f136d2c3ca54842f) includes the B-panel token IDs, selected states, fitted J matrices, masks, calibration and historical replay code. It is independent of the GitHub repository's privacy. Keep its files outside this checkout. Review any downloaded code before running it.

```sh
export STARTER="$HOME/gemma-free-starter"
python -m pip install huggingface_hub
hf download CalebBriggs/gemma-4-31b-free-tokens --repo-type dataset \
  --revision 261ebd98da1d806ba1339067f136d2c3ca54842f --local-dir "$STARTER" \
  --include "*.py" "*.json" "*.npz" "H57_first2.npy" "lens/H45.npy" "lens/H57.npy" "README.md"
python "$STARTER/free_tokens.py" --counts-only
python "$STARTER/free_tokens.py"
python reference/switch/retest.py --starter "$STARTER"
```

This subset is approximately 241 MB. Use `--include "lens/*.npy"` with the same revision for the full 59-matrix fit (6.83 GB). The starter's historical threshold counts require KL above 1,000 millinats under BOS+self at offsets 8–126. It also defines a separate H45 L417 marker. Neither is the main comparison's four-gate rule.

To recover the context of a B-panel site without storing full documents here, open positions48.npz or positions96.npz from that release. Offset 48 maps to row 0 of the second file. Decode the input through the current token. Keep the next word separate.

```python
import os, numpy as np
from pathlib import Path
from tokenizers import Tokenizer
tok = Tokenizer.from_file(str(Path(os.environ["MODEL"]) / "tokenizer.json"))
d, t = 24, 46
k, row = (48, d) if d < 48 else (96, d - 48)
a = np.load(Path(os.environ["STARTER"]) / f"positions{k}.npz")
print(tok.decode(a["ids"][row, :t+1].tolist()))
print(tok.decode(a["ids"][row, t+1:t+2].tolist()))
```

## With local weights

Use [google/gemma-4-31B base](https://huggingface.co/google/gemma-4-31B/tree/5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89) under its own terms. Set `MODEL` to the directory with config, tokenizer, safetensors index and shards. The score check reads four rows and associated norm gains, verifies config and uses the saved covariance. It needs no Torch. It was tested on the starter examples with maximum score discrepancy below 0.0006 SD relative to the original B-panel files. Pass `--input path.npy` for your own H45 array with last dimension 5,376.

```sh
python scripts/probe.py --model "$MODEL" --examples "$STARTER/examples.npz"
```

To replay direct and Jacobian top-six rankings, run the final three blocks at a saved location, or repeat a switch and transplant, use a POSIX host with sufficient memory. The starter lists the original package versions. The blocks are streamed one at a time. The switch retest reads the whole checkpoint from disk over the course of a run. Make sure no other large jobs are active.

```sh
python -m pip install torch==2.14.0 transformers==5.16.1 safetensors psutil
python "$STARTER/free_tokens.py" --model "$MODEL"
python "$STARTER/last_three.py" --model "$MODEL" --doc 0 --pos 21
python reference/switch/retest.py --starter "$STARTER" --model "$MODEL" --source 0 --destination 3 --depth 57
```

The switch replay is a new implementation. Its starter-only input checks passed during packaging. The 60-block replay was not executed for this release. Check native winners and probability discrepancies before interpreting new edits. [Study design](switch.md) describes the historical precision and interventions.

## Rebuilding from an archive

[Export code](../tools/export.py) is provenance for the main arrays and method excerpts. [Switch export](../reference/switch/export.py) lists source arrays for that study. These require the original project, including intermediate captures and, for token decoding, a compatible tokenizer. [Title histories](../tools/export_titles.py), [later readers](../tools/export_later.py) and [the position index](../tools/export_positions.py) have separate exporters. The position index reads the other exported tables and the original starter, so it comes last. The full source panels, activations, model weights and filesystem are outside the GitHub release. Results on the 380 and 204 panels support new analyses of saved outcomes, but rebuilding those exact windows from public corpus names alone is not guaranteed. Keep reanalyses on a new population separate. After a deliberate data update run `python tools/index.py` and inspect the checksum diff.
