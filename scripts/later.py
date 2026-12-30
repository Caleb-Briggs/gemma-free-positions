"""Read every later outcome within a source run. All positions include BOS at zero."""

import argparse
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"


def load():
    with np.load(DATA / "later/readers.npz", allow_pickle=False) as z:
        return dict(z)


def runs(a, j):
    """Return all valid arms and reader positions for a single source.

    The first reader is the source itself. Axis order is reader, arm.
    """
    lo, hi = a["offset"][j : j + 2]
    n = int(a["active"][j])
    lp = a["written"][lo:hi, :n].astype(float)
    return dict(
        arm=a["arms"][:n],
        reader=np.arange(a["t"][j], a["ends"][j] - 1),
        p=np.exp(lp),
        loss_change=(lp[:, :1] - lp) * 1000,
        kl=a["kl"][lo:hi, :n],
        winner=a["winner"][lo:hi, :n],
    )


def verify(a):
    with np.load(DATA / "switch/cause.npz", allow_pickle=False) as c:
        for k in ("d", "t", "ref"):
            np.testing.assert_array_equal(c[k][a["row"]], a[k])
        arms = [list(c["arms"]).index(k) for k in ("native", "pair", "fixed")]
        home = np.exp(c["end_gold"][a["row"]][:, arms, 0, 0])
    assert len(a["t"]) == 9 and a["offset"][-1] == 5876
    assert list(a["arms"][:7]) == [
        "real",
        "pair",
        "fixed",
        "late.pair",
        "back.pair",
        "late.fixed",
        "back.fixed",
    ]
    for j, t in enumerate(a["t"]):
        x = runs(a, j)
        assert a[f"att{j}"].shape == (3, len(x["arm"]), 32, len(x["reader"]))
        np.testing.assert_allclose(x["p"][0, :3], home[j], atol=0.00003)
        np.testing.assert_allclose(
            x["p"][0, :7], x["p"][0, [0, 1, 2, 1, 0, 2, 0]], atol=0.00003
        )
        assert (x["winner"][0, :7] == a["ref"][j]).all()
        assert len(x["reader"]) == x["p"].shape[0]
        assert (x["kl"][:, 0] < 0.02).all()
        if j == 0:
            assert (x["p"][0, 7:] > 0.995).all()
            targets = [91, 562, 104, 350]
            for arm in (3, 5, 7, 8, 9, 10):
                order = np.argsort(-x["loss_change"][1:, arm])[:4]
                np.testing.assert_array_equal(x["reader"][1:][order] + 1, targets)
            rows = np.array(targets) - t - 1
            assert (x["loss_change"][rows, 1] > 0).all()
            assert (x["loss_change"][rows, 4] < 0).all()
            np.testing.assert_allclose(
                100 * x["p"][rows[1], [0, 1, 3, 4]],
                [49.1165, 45.8116, 42.819, 49.8688],
                atol=0.0002,
            )
        if j in (5, 6):
            row = 1 + np.argmin(x["loss_change"][1:, 1])
            assert x["reader"][row] + 1 == {5: 159, 6: 196}[j]
            assert x["loss_change"][1:, 1].sum() > 0
    print("Verified all nine sources, 5,867 later predictions and original source IDs.")


def main():
    a = load()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", nargs="?", help="B:window:position")
    parser.add_argument(
        "--target", type=int, help="printed token offset, one beyond the reader"
    )
    args = parser.parse_args()
    keys = [f"B:{d}:{t}" for d, t in zip(a["d"], a["t"])]
    if not args.site:
        if args.target is not None:
            parser.error("--target requires a source site")
        verify(a)
        print(
            "Site       Answer       Later rows   Pair change in total later loss (mnat)"
        )
        for j, key in enumerate(keys):
            x = runs(a, j)
            print(
                f"{key:10} {a['answers'][j]:12} {len(x['reader']) - 1:6} "
                f"{x['loss_change'][1:, 1].sum():12.2f}"
            )
        return
    if args.site not in keys:
        parser.error("Available sources are " + ", ".join(keys))
    j = keys.index(args.site)
    x = runs(a, j)
    target = int(a["t"][j] + 1) if args.target is None else args.target
    if target - 1 not in x["reader"]:
        parser.error(
            f"Printed target must lie between {a['t'][j] + 1} and {a['ends'][j] - 1}"
        )
    q = target - 1 - a["t"][j]
    labels = json.loads((DATA / "later/labels.json").read_text())["printed"][str(j)]
    word = a["answers"][j] if q == 0 else labels.get(str(target), "(label omitted)")
    print(
        f"Source {args.site}, reader {target - 1}, printed target {target} {str(word)!r}"
    )
    print("Arm                  P(printed)     Loss change (mnat)     KL (mnat)")
    for i, name in enumerate(x["arm"]):
        donor = a["other"][j, i]
        label = name if donor < 0 else f"{name} {keys[donor]}"
        print(
            f"{label:20} {x['p'][q, i]:12.6g} {x['loss_change'][q, i]:18.3f} {x['kl'][q, i]:15.3f}"
        )


if __name__ == "__main__":
    main()
