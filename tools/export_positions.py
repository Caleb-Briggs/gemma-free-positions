"""Build the site index. Only packaging needs the original tokenizer and starter."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = DATA / "positions"


def load(name):
    with np.load(DATA / (name + ".npz"), allow_pickle=False) as z:
        return dict(z)


def index(pairs):
    rows = {}
    for i, (d, t) in enumerate(pairs):
        assert (d, t) not in rows
        rows[d, t] = i
    return rows


def build(root):
    OUT.mkdir(exist_ok=True)
    tok = Tokenizer.from_file(str(root / "assets/models/gemma-4-31B/tokenizer.json"))
    starter = root / "workbench/free-token-release/starter"
    with np.load(starter / "positions48.npz", allow_pickle=False) as z:
        jl = {k: z[k] for k in ("jlens45", "jlens57")}
    np.savez_compressed(OUT / "jlens.npz", **jl)
    a, r, sw, c, tr, later, four, joint, w, kl = map(
        load,
        [
            "cohort/panels",
            "cohort/restart",
            "switch/switch",
            "switch/cause",
            "switch/trade",
            "later/readers",
            "gates/four-test",
            "gates/joint",
            "switch/words",
            "switch/kl",
        ],
    )
    spec = json.loads((DATA / "gates/spec.json").read_text())
    positions = {
        "restart": index(zip(r["doc"], r["pos"])),
        "four": index(spec["sites"]),
    }
    for name, z in [
        ("switch", sw),
        ("cause", c),
        ("trade", tr),
        ("later", later),
        ("joint", joint),
    ]:
        positions[name] = index(zip(z["d"], z["t"]))
    words = index(zip(w["d"], w["t"]))
    kl_rows = index(zip(kl["d"], kl["t"]))
    ids = {}
    for z, d, t, k in [
        (r, "doc", "pos", "input_id"),
        (tr, "d", "t", "current"),
        (sw, "d", "t", "current"),
        (c, "d", "t", "current"),
    ]:
        for i, j, v in zip(z[d], z[t], z[k]):
            assert ids.setdefault((i, j), v) == v
    vocab = set()
    for z, keys in [
        (a, "read top"),
        (jl, "jlens45 jlens57"),
        (r, "ids input_id"),
        (four, "top"),
        (joint, "read top"),
        (sw, "current read_ids end_ids"),
        (c, "read_ids end_ids"),
        (tr, "current held_ids home_ids exchange_ids path_ids"),
        (w, "current ref read_ids end_ids exchange_ids"),
        (later, "held_ids winner"),
    ]:
        for k in keys.split():
            vocab.update(int(i) for i in np.unique(z[k]) if i >= 0)
    table = {str(i): tok.decode([i], skip_special_tokens=False) for i in sorted(vocab)}
    (OUT / "pieces.json").write_text(
        json.dumps(table, ensure_ascii=False, indent=1) + "\n"
    )
    header = [
        "site",
        "panel",
        "doc",
        "pos",
        "input_id",
        "favorite_id",
        "p",
        "z45",
        "rank57",
        "first57_id",
        "class_b",
        "idle_b",
        "genre",
        "mark417",
        "screen_high",
        *positions,
        "words",
        "kl",
    ]
    with (OUT / "sites.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        for d, t in np.ndindex(a["p"].shape):
            key = d, t
            writer.writerow(
                [
                    f"B:{d}:{t}",
                    "B",
                    d,
                    t,
                    ids.get(key),
                    a["top"][key],
                    a["p"][key],
                    a["z"][key],
                    a["rank"][key],
                    a["read"][d, t, 0],
                    a["cls"][key],
                    a["idle"][key],
                    None,
                    None,
                    None,
                    *[m.get(key) for m in positions.values()],
                    None,
                    None,
                ]
            )
        for (d, t), i in words.items():
            writer.writerow(
                [
                    f"W:{d}:{t}",
                    "W",
                    d,
                    t,
                    w["current"][i],
                    w["ref"][i],
                    w["confidence"][i],
                    w["score45"][i, 0],
                    1 + w["read_rank"][i, 0, 0],
                    w["read_ids"][i, 0, 0],
                    None,
                    None,
                    w["kind"][d],
                    w["mark"][i],
                    int(w["F"][i]),
                    *[None for _ in positions],
                    i,
                    kl_rows.get((d, t)),
                ]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    build(parser.parse_args().root)
