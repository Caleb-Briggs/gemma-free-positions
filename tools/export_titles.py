"""Extract the synthetic title panels from the research tree. No model needed."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer


def main(root):
    original = root / "outputs/free-20261226"
    target = Path(__file__).resolve().parents[1] / "data/titles"
    target.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(root / "assets/models/gemma-4-31B/tokenizer.json"))
    sources = [original / name for name in ("fifth.npz", "returning.npz")]
    provenance = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    h, r = (np.load(p, allow_pickle=False) for p in sources)
    # Keep all title histories, excluding only the separate dictionary-state intervention.
    keep = np.flatnonzero(~np.char.startswith(h["choice"], "card"))
    forward = {key: h[key] for key in ("x", "L", "phrase", "path", "items", "at", "hint_ids", "hint_val", "z45")}
    forward["choice"] = h["choice"][keep]
    for key in ("pr", "ids", "val", "kl", "tv"):
        forward[key] = h[key][:, :, keep]
    # Paired histories differ in one token. Only include the synthetic book template.
    rows = np.flatnonzero(r["titles"])
    assert len(rows) == 42 and np.array_equal(rows[::2] + 1, rows[1::2])
    arms = np.flatnonzero(np.isin(r["name"], ["live", "S", "all", "P"]) &
                         np.isin(r["op"], ["none", "key", "val", "both"]))
    paired = dict(row=rows, arm=arms, closing=r["closing"])
    for key in ("level", "high", "op", "name"):
        paired[key] = r[key][arms]
    for key in ("at", "earlier", "word0", "word1"):
        paired[key] = r[key][rows]
    paired["prefix"] = np.array([tok.decode(r["ids"][j, :r["at"][j]+1].tolist()) for j in rows])
    for key in ("mark", "draft_ids", "draft_val", "out_ids", "out_val", "chance"):
        paired[key] = r[key][rows][:, arms]
    assert np.array_equal(paired["word1"][::2], h["items"][::8, 1])
    assert np.array_equal(paired["word0"][::2], h["items"][::8, 0])
    np.savez_compressed(target / "repeat.npz", **forward)
    np.savez_compressed(target / "swap.npz", **paired)
    codes = np.unique(np.concatenate([a[key].ravel() for a, keys in [
        (paired, ("draft_ids", "out_ids")), (forward, ("items", "hint_ids", "ids"))] for key in keys]))
    vocab = {str(i): tok.decode([int(i)], skip_special_tokens=False) for i in codes}
    for name, obj in [("tokens", vocab), ("inputs", provenance)]:
        (target / f"{name}.json").write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
