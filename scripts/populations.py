"""Recompute H49 and both confidence studies. No checkpoint required."""

from pathlib import Path
import csv, json, argparse
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"


def cohorts(conf=0.90, high=2.5, low=1):
    a = np.load(DATA / "cohort/panels.npz")
    b = np.load(DATA / "cohort/restart.npz")
    d, t = b["doc"], b["pos"]
    x = np.arange(128)[None, :]
    eligible = (x >= 8) & (x < 120) & (a["p"] >= conf)
    keep = a["idle"] < 0.5
    hi, lo, far = a["z"] > high, a["z"] < low, a["rank"] > 20
    labels = {
        "F": hi & keep & far,
        "O": lo & keep & (a["rank"] <= 5),
        "high probe only": hi,
        "low probe only": lo,
        "all confident": np.ones_like(hi),
    }
    defaults = (conf, high, low) == (0.9, 2.5, 1)
    if defaults:
        for k in ["F", "O"]:
            assert np.array_equal(eligible & labels[k], eligible & (a["cls"] == k))
    assert len(set(zip(d, t))) == len(d)
    assert eligible.sum() == eligible[d, t].sum(), (
        "Missing replay rows at this confidence"
    )
    ids = b["ids"][:, :, 0]
    prob = np.exp(b["lp"][:, :, 0])
    passed = (ids == ids[:, :1]) & (np.abs(prob - prob[:, :1]) < 0.05)
    kl = b["kl"]
    names = list(b["names"])
    late, patch = names.index("alone"), names.index("F:C2@2")
    print(
        "Group, n, rank>20, KL(BOS+self), KL(BOS+first+self), late top retained, H2 successes"
    )
    for label, mask in labels.items():
        m = eligible & mask
        r = m[d, t]
        if not r.any():
            continue
        print(
            f"{label:19} {m.sum():5d} {far[m].sum():5d} {a['bos_kl'][m].mean():9.2f} {kl[r, late].mean():9.2f} {(ids[r, late] == ids[r, 0]).sum():5d} {passed[r, patch].sum():5d}"
        )
        for q in [d < 48, d >= 48]:
            rr = q & r
            if not rr.any():
                continue
            print(
                "  panel",
                48 if q[0] else 96,
                "n",
                rr.sum(),
                "late/patch mean KL",
                np.round(kl[rr][:, [late, patch]].mean(0), 2),
            )
    print("Arm, n passed, mean and median KL in mnat, first F then O")
    selected = [(eligible & labels[label])[d, t] for label in ["F", "O"]]
    for j, name in enumerate(names):
        row = []
        for mask in selected:
            if name == "F:C2@2other":
                mask = mask & b["other_available"]
            v = kl[mask, j]
            row.append(
                f"{passed[mask, j].sum():4}/{mask.sum():4} {v.mean():8.2f} {np.median(v):8.3f}"
                if len(v)
                else "-"
            )
        print(f"{name:18}", *row)
    for label, mask in zip("FO", selected):
        print(
            label,
            "larger impact from H49 patch",
            np.sum(kl[mask, patch] > kl[mask, late]),
            "from late restriction",
            np.sum(kl[mask, patch] < kl[mask, late]),
        )
    if defaults:
        expected = {
            "F": [276, 56],
            "F:C2": [440, 295],
            "F:rand": [277, 61],
            "O:C2": [15, 84],
            "F:C2@2": [429, 290],
        }
        for name, want in expected.items():
            assert [passed[m, names.index(name)].sum() for m in selected] == want
        assert [m.sum() for m in selected] == [445, 1423]
        np.testing.assert_allclose(
            [kl[m, late].mean() for m in selected], [3277, 13.3], atol=0.51
        )
        np.testing.assert_allclose(
            [kl[m, patch].mean() for m in selected], [48.5, 2471], atol=0.51
        )

        # Post hoc subgroup selected by a response, not a population rate.
        group = selected[1] & passed[:, names.index("F:C2")]
        print(
            "On",
            group.sum(),
            "ordinary positions passing H49 C2, retained winner and within 5 pp",
        )
        for name, want in [
            ("alone", (295, 285)),
            ("F:C2-alone", (81, 18)),
            ("F:C2-endonly", (291, 200)),
        ]:
            i = names.index(name)
            counts = (
                int((ids[group, i] == ids[group, 0]).sum()),
                int(passed[group, i].sum()),
            )
            assert counts == want
            print(name, counts)


def ranks():
    T = DATA / "rank"
    v = np.genfromtxt(T / "discovery.csv", delimiter=",", names=True)
    groups = list(csv.DictReader((T / "h57-h59-median-rank.csv").open()))
    print("Confidence lower %, count, median direct rank H57/58/59")
    for row in groups:
        lo, hi = np.array([row["lower_pct"], row["upper_pct"]], "f") / 100
        p = v["p"].astype("f")
        m = (p >= lo) & ((p < hi) | (hi == 1))
        assert m.sum() == int(row["positions"])
        med = []
        for h in (57, 58, 59):
            r = v["rank" + str(h)][m]
            med.append(np.median(r))
            assert med[-1] == float(row[f"H{h}_median"])
            for k in [20, 1000]:
                assert (r > k).sum() == int(row[f"H{h}_outside_{k}"])
        print(row["lower_pct"], m.sum(), *med)
    print(
        "H59 in highest bin: first, outside 20, outside 1000, worst",
        sum(r == 1),
        sum(r > 20),
        sum(r > 1000),
        int(max(r)),
    )
    v = np.genfromtxt(T / "holdout.csv", delimiter=",", names=True)
    print("Holdout: n, rank >20, rank >1000, retained probability <.1, >.9")
    p, r, q, z = [v[k] for k in ("p", "rank57", "p_muted", "z")]
    assert len(p) == 4216
    for name, m in [
        ("all", p >= 0),
        ("z>=3", z >= 3),
        ("z<1", z < 1),
        ("muted<.1", q < 0.1),
        ("muted>.9", q > 0.9),
    ]:
        print(
            name,
            m.sum(),
            sum(r[m] > 20),
            sum(r[m] > 1000),
            sum(q[m] < 0.1),
            sum(q[m] > 0.9),
        )
    masks = [(p >= 0.98) & (p < 0.995), p >= 0.999]
    strata = [q < 0.1, (q >= 0.1) & (q <= 0.9), q > 0.9]
    amounts = np.array([[(g & m).sum() for g in strata] for m in masks])
    rates = np.array([[(r[g & m] > 1000).mean() for g in strata] for m in masks])
    shares = amounts / amounts.sum(1, keepdims=True)
    a, b = (shares * rates).sum(1)
    mix = (shares[1] - shares[0]) @ rates.mean(0)
    within = (rates[1] - rates[0]) @ shares.mean(0)
    ref = json.loads((T / "composition-holdout.json").read_text())["primary"]
    np.testing.assert_allclose([a, b, b - a, mix, within], ref["measurements"][:5])
    print(
        "Rank >1000, 98–99.5% versus >=99.9%. Low, high, delta, mix, within (pp)",
        np.round(100 * np.array([a, b, b - a, mix, within]), 3),
    )
    z = np.load(T / "rescue.npz")
    m = q < 0.1
    assert np.array_equal(
        np.array([v["doc"][m], v["pos"][m]]), np.stack([z["doc"], z["pos"]])
    )
    idx = json.loads((T / "rescue.json").read_text())["labels"].index
    ok = np.exp(z["target_lp"][:, :, 0]) > 0.9
    for tag in ["", "live/", "ban/"]:
        n, s = [ok[:, idx(tag + k)] for k in ("N", "R+")]
        print(
            "Recovered >90% among",
            len(n),
            tag or "fixed",
            "last 3, repeat+successor, either, union",
            n.sum(),
            s.sum(),
            (n | s).sum(),
            ok[:, idx(tag + "union")].sum(),
        )


if __name__ == "__main__":
    ps = argparse.ArgumentParser(description=__doc__)
    ps.add_argument("--confidence", type=float, default=0.90)
    ps.add_argument("--high", type=float, default=2.5)
    ps.add_argument("--low", type=float, default=1)
    a = ps.parse_args()
    if not (0.9 <= a.confidence <= 1 and a.high > a.low):
        ps.error("Need confidence in [.90,1] and high > low")
    cohorts(a.confidence, a.high, a.low)
    ranks()
