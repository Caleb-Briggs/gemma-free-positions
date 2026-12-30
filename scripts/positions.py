"""Look up an observed position across the released datasets. No model needed."""

import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
FILES = {
    "restart": "cohort/restart",
    "four": "gates/four-test",
    "switch": "switch/switch",
    "cause": "switch/cause",
    "trade": "switch/trade",
    "later": "later/readers",
    "joint": "gates/joint",
    "words": "switch/words",
    "kl": "switch/kl",
}


def rows():
    """Iterate the CSV with numeric types and None for absent measurements."""
    text = {"site", "panel", "class_b", "genre"}
    floats = {"p", "z45", "idle_b", "mark417"}
    with (DATA / "positions/sites.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            yield {
                k: None
                if not v
                else v
                if k in text
                else float(v)
                if k in floats
                else int(v)
                for k, v in row.items()
            }


@lru_cache(maxsize=None)
def _load(name):
    with np.load(DATA / (name + ".npz"), allow_pickle=False) as z:
        return dict(z)


@lru_cache(maxsize=1)
def _pieces():
    return json.loads((DATA / "positions/pieces.json").read_text())


def piece(k):
    return None if k is None else _pieces()[str(k)]


def linked(row):
    """Names and row numbers for the site. Pair and time axes are separate."""
    return {name: row[name] for name in FILES if row[name] is not None}


def describe(row):
    d, t = row["doc"], row["pos"]
    result = {
        "site": row["site"],
        "input": piece(row["input_id"]),
        "favorite": piece(row["favorite_id"]),
        "p": row["p"],
        "z45": row["z45"],
        "rank57": row["rank57"],
    }
    if row["panel"] == "B":
        direct = _load("cohort/panels")["read"][d, t]
        if d < 48:
            for name, z in _load("positions/jlens").items():
                result[name] = list(map(piece, z[d, t]))
    else:
        direct = _load("switch/words")["read_ids"][row["words"], 0]
    result["direct57"] = list(map(piece, direct))
    result["rows"] = linked(row)
    return result


def verify():
    """Check every join against the original arrays, including row zero."""
    panel = _load("cohort/panels")
    sites = list(rows())
    assert len(sites) == len({r["site"] for r in sites}) == 144 * 128 + 676
    for r in sites:
        d, t = r["doc"], r["pos"]
        assert r["site"] == f"{r['panel']}:{d}:{t}"
        if r["panel"] == "B":
            assert r["favorite_id"] == panel["top"][d, t]
            assert r["rank57"] == panel["rank"][d, t] and r["z45"] == panel["z"][d, t]
            assert r["first57_id"] == panel["read"][d, t, 0]
            assert np.float32(r["p"]) == panel["p"][d, t]
        else:
            w, i = _load("switch/words"), r["words"]
            assert r["panel"] == "W" and r["screen_high"] == int(w["F"][i])
            assert r["rank57"] == 1 + w["read_rank"][i, 0, 0]
            assert r["first57_id"] == w["read_ids"][i, 0, 0]
            assert piece(r["input_id"]) == w["input_piece"][i]
            assert piece(r["favorite_id"]) == w["predicted_piece"][i]
            assert np.float32(r["p"]) == w["confidence"][i]
    spec = json.loads((DATA / "gates/spec.json").read_text())
    for name, file in FILES.items():
        z = _load(file)
        selected = sorted(
            (r for r in sites if r[name] is not None), key=lambda r: r[name]
        )
        if name == "four":
            expected = spec["sites"]
        elif name == "restart":
            expected = list(zip(z["doc"], z["pos"]))
        else:
            expected = list(zip(z["d"], z["t"]))
        assert len(selected) == len(expected)
        for i, (row, key) in enumerate(zip(selected, expected)):
            assert row[name] == i and (row["doc"], row["pos"]) == tuple(key)
            assert row["panel"] == ("W" if name in {"words", "kl"} else "B")
            if "ref" in z:
                assert row["favorite_id"] == z["ref"][i]
            if "current" in z:
                assert row["input_id"] == z["current"][i]
            if name == "restart":
                assert (
                    row["input_id"] == z["input_id"][i]
                    and row["favorite_id"] == z["ids"][i, 0, 0]
                )
            if name in ("four", "joint"):
                assert row["favorite_id"] == z["top"][i, 0, 0]
        print(file, len(selected), "linked positions")
    for arr in [_load("positions/jlens"), {"read": panel["read"]}]:
        for values in arr.values():
            assert all(piece(k) is not None for k in np.unique(values))
    print(len(sites), "unique position keys verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sites", nargs="*", help="position keys such as B:64:88")
    args = parser.parse_args()
    if args.sites:
        table = {r["site"]: r for r in rows()}
        for key in args.sites:
            if key not in table:
                parser.error(f"Position {key} is outside this index")
            print(json.dumps(describe(table[key]), ensure_ascii=False, indent=2))
    else:
        verify()
