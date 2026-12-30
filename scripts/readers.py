"""Four gate screen, interventions and reader comparison on saved results."""

from pathlib import Path
import json
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"


def gates():
    T = DATA / "gates"
    z = np.load(T / "compared.npz")
    late = z["ids"]
    read = z["read"] == z["winner"][:, None]
    absent, seen = ~read.any(1), read[:, :5].any(1)
    other = ~np.isin(np.arange(len(read)) // 112, [24, 25, 7, 22, 35])
    ref = json.loads((T / "summary.json").read_text())
    for cutoff in [0.9, 0.98, 0.0]:
        keep = (z["p"] >= cutoff) & other
        for n in [1, 3, 5, 24]:
            stats = []
            for group in [absent, seen]:
                m = keep & group
                stats.append(
                    np.stack(
                        [
                            np.bincount(row[m, :n].ravel(), minlength=21504)
                            for row in late
                        ]
                    )
                    / m.sum()
                )
            diff = stats[0] - stats[1]
            top = np.argsort(-diff.ravel(), kind="stable")[:6]
            labels = [
                f"{45 + a}.{b}" for a, b in zip(*np.unravel_index(top, diff.shape))
            ]
            assert (
                labels
                == ref["under_other_scoring_rules"][f"{cutoff}_{n}_43"]["leading"]
            )
            if n == 1:
                print(
                    f"Across 43 windows, p >= {cutoff}, difference in first-place rates (pp)"
                )
                print(list(zip(labels, (100 * diff.ravel()[top]).round(3).tolist())))
    labels = json.loads((T / "spec.json").read_text())["tags"]
    y = np.load(T / "four-test.npz")["top"][:, :, 0]
    changed = y != y[:, :1]
    target = changed[:, labels.index("every")]
    print(
        "Changed winner out of 169. Last column counts recoveries among the 39 changes."
    )
    for i, k in enumerate(labels):
        print(f"{k:16}", changed[:, i].sum(), (target & ~changed[:, i]).sum())
    assert target.sum() == 39
    assert sum(target & ~changed[:, labels.index("savePast")]) == 36
    r = np.load(T / "joint.npz")
    a = np.load(DATA / "cohort/panels.npz")
    p = (r["d"], r["t"])
    hi = (a["z"][p] > 2.5) & (a["p"][p] >= 0.9) & (a["idle"][p] < 0.5)
    changes = r["top"][:, :, 0] != r["top"][:, :1, 0]
    print("Separate H52 study, high score, confident, nonresting, n", hi.sum())
    for i, name in enumerate(r["conditions"]):
        print(
            name,
            changes[hi, i].sum(),
            "median KL",
            round(float(np.median(r["kl"][hi, i])), 3),
        )


def readers():
    T = DATA / "lens"
    z = np.load(T / "reader-comparison.npz")
    r = np.load(T / "paired.npz")
    for h, byfit in zip(z["depths"], z["ids"]):
        ref = r[f"jlens{h}"]
        for name, v in zip(z["fits"], byfit):
            print(
                h,
                name,
                "leader and all six matching historical reading, /12",
                sum(v[:, 0] == ref[:, 0]),
                sum((v == ref).all(1)),
            )
            if name == "FineWeb200":
                assert np.array_equal(ref, v)
    rows = json.loads((T / "reader-overlap.json").read_text())
    conditions = json.loads((T / "conditions.json").read_text())
    variants = {h: np.load(T / f"variants-H{h}.npz") for h in [30, 45]}
    for row in rows:
        z = variants[row["H"]]
        assert z["readers"][[0, 2]].tolist() == ["gain_direct", "token_normalized"]
        select = [
            i
            for i, c in enumerate(conditions)
            if (c["support"], c["treatment"]) == (row["support"], row["treatment"])
        ]
        pred = z["top20_ids"][[0, 2]][:, select, :10]
        actual = [len(set(a) & set(b)) for a, b in zip(*pred)]
        assert actual == [e["shared_top10_tokens"] for e in row["per_item"]]
        mean = np.mean([e["shared_top10_tokens"] for e in row["per_item"]])
        assert np.isclose(mean, row["mean_shared_top10"])
        if row["support"] == "NonNorm5323":
            print(
                "Mean shared tokens in top 10",
                row["H"],
                row["treatment"],
                round(mean, 3),
            )
    rows = json.loads((T / "natural-population-rank-fidelity.json").read_text())
    for row in rows:
        if row["corpus"] == "all" and row["k"] == 10:
            print(
                row["layer"],
                row["condition"],
                "top 10 overlap with full",
                round(row["mean"], 4),
            )


if __name__ == "__main__":
    gates()
    readers()
