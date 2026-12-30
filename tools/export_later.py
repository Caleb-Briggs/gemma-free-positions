"""Package downstream measurements from the original nine interventions.

Usage: python tools/export_later.py /path/to/research/root
Requires tokenizers for the sparse vocabulary labels. No checkpoint load.
"""

from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
from tokenizers import Tokenizer

DEST = Path(__file__).resolve().parents[1] / "data/later"


def export(root):
    source = root / "outputs/choice-20261228/followwork.npz"
    tok = Tokenizer.from_file(str(root / "assets/models/gemma-4-31B/tokenizer.json"))
    with np.load(source, allow_pickle=False) as a:
        fields = "d t row ref F focus ends arms active other offset written kl held_ids held_rank".split()
        out = {k: a[k] for k in fields}
        ids = a["ids"]
        # Leave out article token sequences, hidden states and model parameters.
        # Keep each measured probability and enough labels to follow the examples.
        out["winner"] = a["top"][:, :, 0]
        out["answers"] = np.array([tok.decode([int(k)]).strip() for k in out["ref"]])
        out["lens"] = np.array(
            [
                [
                    [tok.decode([int(k)], skip_special_tokens=False) for k in group[:6]]
                    for group in trial
                ]
                for trial in out["held_ids"]
            ]
        )
        labels = {}
        for j, (lo, hi) in enumerate(zip(out["offset"], out["offset"][1:])):
            t, end, n = (int(out[k][j]) for k in ("t", "ends", "active"))
            assert hi - lo == end - t - 1
            assert ids[j, t + 1] == out["ref"][j]
            out[f"att{j}"] = a[f"att{j}"][:, :, :, t : end - 1].copy()
            # Preserve symmetric extremes and the earlier exploratory readers.
            loss = out["written"][lo + 1 : hi, :1] - out["written"][lo + 1 : hi, 1:n]
            ordered = np.argsort(loss, axis=0)
            qs = set(
                (np.concatenate([ordered[:4], ordered[-4:]]).ravel() + t + 1).tolist()
            )
            qs.update(int(q) for i, q in out["focus"] if i == j)
            labels[str(j)] = {
                str(q + 1): tok.decode([int(ids[j, q + 1])], skip_special_tokens=False)
                for q in sorted(qs)
            }
    DEST.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DEST / "readers.npz", **out)
    meta = {
        "input": source.relative_to(root).as_posix(),
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "printed": labels,
    }
    (DEST / "labels.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    export(parser.parse_args().root)
