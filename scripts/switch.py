"""Audit the saved head edit, transfers, late masks, and neuron experiments."""
import argparse
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data/switch"


def load(name):
    with np.load(DATA / (name + ".npz"), allow_pickle=False) as f:
        return dict(f)


def home(a, arm="pair"):
    """Return boolean position masks, preserving indexing into a and pair."""
    i = a["arms"].tolist().index(arm)
    hit = a["end_ids"][..., 0] == a["ref"][:, None, None]
    needs = a["F"] & hit[:, 0, 0] & ~hit[:, 0, 1]
    success = needs & hit[:, i, 0] & hit[:, i, 1]
    strong = success & (np.exp(a["end_gold"][:, i, 1, 0].astype(float)) > 0.9)
    return needs, success, strong


def independent(by_token=False):
    a, k, panel = map(load, ["words", "kl", "screen"])
    t = np.arange(512)
    eligible = (t >= 8) & (t < 511) & panel["word_in"] & panel["word_out"] & (panel["p"] >= .9)
    marked = eligible & (panel["mark"] > .8) & ~panel["top8"]
    assert len(np.unique(panel["kinds"])) == 17
    f = a["F"]
    assert np.array_equal(np.argwhere(marked), np.column_stack((a["d"][f], a["t"][f])))
    assert np.array_equal(k["row"], np.flatnonzero(f))
    for field in ("d", "t", "ref"):
        assert np.array_equal(k[field], a[field][f])
    assert list(a["arms"][:2]) == list(a["traded"][:2]) == ["native", "pair"]
    ids = a["end_ids"][f, :2, :2, 0].reshape(-1, 4)
    assert np.array_equal(k["archive_top"], ids) and np.array_equal(k["top"], ids)
    assert abs(k["gold"] - k["archive_p"]).max() < .002
    needs, success, strong = home(a)
    assert [int(x.sum()) for x in (f, needs, success, strong)] == [526, 312, 149, 128]
    assert (ids[:, 0] == ids[:, 2]).all()
    print("Independent: selected, needed, switched, switched over 90%, changed intact winner")
    print(f.sum(), needs.sum(), success.sum(), strong.sum(), (ids[:, 0] != ids[:, 2]).sum())
    prob = np.exp(a["end_gold"][:, 1, 1, 0].astype(float))
    print("Switched with restricted P(reference) below .5:", (success & (prob < .5)).sum())
    ordinary = (a["score45"][:, 1] < 1) & (a["read_rank"][:, 1, 0] < 5)
    assert (success & ordinary).sum() == 104
    print("Switched and now below 1 SD with H57 rank <=5:", (success & ordinary).sum())
    print("Mean/median KL in mnat:", "  ".join(k["names"]))
    for name, sel in [("all", f), ("needed", needs), ("success", success),
                      ("over90", strong), ("failure", needs & ~success)]:
        kl = k["kl"][sel[f]]
        if name == "needed":
            np.testing.assert_allclose(kl.mean(0)[[0, 3]], [1.47117, 5833.04481], atol=.0001)
            np.testing.assert_allclose(np.median(kl, axis=0)[[0, 3]], [.11603, 2356.19534], atol=.0001)
        print(name, len(kl), " ".join(f"{m:.4f}/{d:.4f}" for m, d in zip(kl.mean(0), np.median(kl, 0))))
    the = a["input_piece"] == " the"
    assert (sum(needs & ~the), sum(success & ~the)) == (261, 118)
    if by_token:
        print("Input, successes, denominator, >90%, distinct documents in denominator")
        for tok in np.unique(a["input_piece"][needs]):
            w = (a["input_piece"] == tok) & needs
            print(repr(tok), sum(w & success), w.sum(), sum(w & strong), len(set(a["d"][w])))
    # Include all saved eligible cross-article pairs, then condition on both needing late help.
    good = (f[:, None] & f & (a["current"][:, None] == a["current"]) &
            (a["ref"][:, None] != a["ref"]) & (a["d"][:, None] != a["d"]))
    assert np.array_equal(a["pair"], np.argwhere(good))
    src, dst = a["pair"].T
    both = needs[src] & needs[dst]
    assert (len(src), sum(both), len(set(src[both]))) == (7698, 5992, 190)
    print("H57 transfer: source, destination, other")
    for j, arm in enumerate(a["traded"]):
        winner = a["exchange_ids"][:, j, 0]
        origin = winner == a["ref"][src]
        target = winner == a["ref"][dst]
        count = tuple(int(sum(both & flag)) for flag in (origin, target, ~(origin | target)))
        if j < 2:
            assert count == [(0, 5962, 30), (2936, 3027, 29)][j]
        print(arm, *count)
        if arm == "pair":
            for at_home in (True, False):
                m = both & (success[src] == at_home)
                n = np.bincount(src[m])
                rate = np.average(origin[m], weights=1 / n[src[m]])
                assert (m.sum(), sum(origin[m])) == ((3430, 2936) if at_home else (2562, 0))
                print("  home success", at_home, "source wins", sum(origin[m]), "/", m.sum(),
                      "equal source weight", round(rate, 4))
    assert home(a, "fixed")[1].sum() == 276


def original():
    a = load("switch")
    needs, success, strong = home(a)
    assert [int(x.sum()) for x in (a["F"], needs, success, strong)] == [445, 228, 74, 62]
    print("Original: selected, needed, switched, switched over 90%")
    print(a["F"].sum(), needs.sum(), success.sum(), strong.sum())
    prev = a["source"] == a["t"] - 1
    assert (sum(prev & needs), sum(prev & success)) == (151, 64)
    print("Best individual source immediately before query:", sum(prev & success), "/", sum(prev & needs))
    top = a["end_ids"][:, :2, :2, 0] == a["ref"][:, None, None]
    inverse = top[:, 0, 0] & top[:, 0, 1] & top[:, 1, 0] & ~top[:, 1, 1]
    for c2, n, k in [(True, 290, 36), (False, 1133, 4)]:
        ordinary = ~a["F"] & (a["covered"] == c2)
        assert (ordinary.sum(), (ordinary & inverse).sum()) == (n, k)
        print("Reverse switch, H49 replacement", c2, k, "/", n)
    c = load("cause")
    assert home(c, "fixed")[1].sum() == 161
    print("Alternative fixed gate edit on original / independent: 161/228, 276/312")


def paths(full=False):
    a = load("trade")
    first = a["the"][:5]
    s, d = a["path"].T
    sel = np.isin(s, first) & np.isin(d, first)
    assert len(set(zip(s[sel], d[sel]))) == sel.sum() == 20
    assert np.all(s != d)
    ref = a["ref"]
    top = a["path_ids"][sel, ..., 0]
    src = top == ref[s[sel], None, None, None]
    dst = top == ref[d[sel], None, None, None]
    assert dst[:, -1, 0, 0].all() and src[:, -1, 1, 0].all()
    assert dst[:, 40-29, 1].all() and src[:, 56-29, 1].all()
    assert src[:, 51-29, 1].sum(0).tolist() == [14, 20]
    changed = top[:, :, 1, 0] != top[:, :, 1, 1]
    assert changed.sum() == 66 and dst[:, :, 1, 0][changed].all()
    print("Transplants at H29-H57 after switch: source / destination / other")
    print("H    intact     restricted")
    for h in (range(29, 58) if full else [29, 40, 44, 51, 56, 57]):
        x, y = src[:, h-29, 1].sum(0), dst[:, h-29, 1].sum(0)
        print(h, *[f"{i:2}/{j:2}/{20-i-j:2} " for i, j in zip(x, y)])
    print("Five home P(reference), native intact/cut and switched intact/cut, pair KL mnat")
    for i, name, kl in zip(first, a["answers"], a["kl_five"]):
        print(name, np.exp(a["home_logp"][i, :2, :, 0].astype(float)).ravel().round(7), round(float(kl), 4))


def donors():
    a = load("donors")
    assert len(a["own"]) == 11 and len(a["source_doc"]) == 1252
    assert int(a["own"][7]) == 829 and int(a["answer"][7]) == 3670
    np.testing.assert_allclose(a["z7"][0, 829], -.21883, atol=.001)
    assert a["lens7"][0, 829] == 3670
    late, joint = [list(a["full0"]).index(x) for x in ("later", "joint")]
    assert a["top0"][[late, joint], 829].tolist() == [3670, 4257]
    print("Queen of the, hotel late only vs early and late, winning probabilities")
    print(np.exp(a["lp0"][[late, joint], 829]))


def pirates():
    v = load("activations")
    q = np.unravel_index(np.argsort(-v["h"][:, 1:], axis=None)[:40], (880, 127))
    assert np.array_equal(v["top_pos"], np.column_stack((q[0], q[1] + 1)))
    assert (q[0][:4] == 37).all()
    print("B37, top activations (input, t, product, signed write)")
    for (d, t), token in zip(v["top_pos"][:4], v["tokens"]):
        print(token, t, round(float(v["h"][d, t]), 3), round(float(v["w"][d, t]), 3))
    p = load("pirates")
    idx = [list(p["advance_labels"]).index(k) for k in ["native", "unit3"]]
    old = np.stack([np.exp(p[f"advance_{k}_logp"][idx].astype(float)) for k in ("native", "muted")])
    new = np.exp(p["end_gold"][:2, :2, 0].astype(float)).T
    np.testing.assert_allclose(old * 100, [[97.7, 97.2], [.94, 96.6]], atol=.051)
    np.testing.assert_allclose(new * 100, [[97.7, 97.2], [10.00, 96.73]], atol=.01)
    print("P(Caribbean), rows intact / cut, columns native / M14.6761 removed")
    print("Fixed weights, BOS+self remaining\n", old.round(6))
    print("Renormalized, BOS+first+self\n", new.round(6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", action="store_true")
    parser.add_argument("--depths", action="store_true")
    args = parser.parse_args()
    independent(args.tokens)
    original()
    paths(args.depths)
    donors()
    pirates()
