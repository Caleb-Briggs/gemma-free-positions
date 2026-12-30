"""Recompute the repeated-title and early context experiments without model weights."""
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data/titles"


def main():
    h = np.load(DATA / "repeat.npz", allow_pickle=False)
    r = np.load(DATA / "swap.npz", allow_pickle=False)
    tokens = json.loads((DATA / "tokens.json").read_text())
    assert list(h["choice"][:2]) == ["native", "blind"]
    assert list(r["closing"]) == ["home", "away", "alone"]
    assert list(r["name"][[0, 6]]) == ["live", "S"]
    assert (r["op"][6], r["level"][6], r["high"][6]) == ("both", 0, 56)
    print("Across 21 titles, numbers winning intact and losing after restriction, mentions 2–6")
    for col, label in enumerate(("Canonical", "Alternate", "Rotated")):
        mask = h["path"] == str(col) * 5
        assert mask.sum() == 21
        right = h["ids"][mask, 1:, :2, 0] == h["items"][mask, col, None, None]
        print(label, (right[:, :, 0] & ~right[:, :, 1]).sum(0), "intact wins", right[:, :, 0].sum(0))
        if col == 1:
            np.testing.assert_array_equal((right[:, :, 0] & ~right[:, :, 1]).sum(0), [5, 10, 11, 17, 10])
            np.testing.assert_allclose(h["pr"][mask, 1, :2, 1], r["chance"][1::2, 0, :, 1][:, [0, 2]],
                                       atol=3e-4, rtol=0)
    for col in (0, 1):
        i = np.flatnonzero((h["phrase"] == "Pride and") & (h["path"] == str(col) * 5)).item()
        print("Pride and" + tokens[str(h["items"][i, col])])
        for j in range(1, 6):
            pct = 100 * np.exp(h["pr"][i, j, :2, col])
            lens = [tokens[str(t)] for t in h["hint_ids"][i, j, :3]]
            print(f"  Mention {j+1}, intact {pct[0]:.4f}%, restricted {pct[1]:.4f}%, "
                  f"H45 z {h['z45'][i, j]:.2f}, H57 {lens}")
            if col == 1 and j == 4:
                np.testing.assert_allclose(pct, [99.47, .143], atol=.005)
                assert [s.strip() for s in lens] == ["Darcy", "Lizzy", "Elizabeth"]
    j = np.flatnonzero(np.char.find(r["prefix"], "Pride and Politics") >= 0).item()
    assert r["at"][j] - r["earlier"][j] == 23
    assert tokens[str(r["word1"][j])] == " Politics"
    print(r["prefix"][j])
    for arm in [0, 6]:
        pct = 100 * np.exp(r["chance"][j, arm, [0, 2], 1])
        correct = r["out_ids"][1::2, arm, :, 0] == r["word1"][1::2, None]
        print(r["name"][arm], "Politics (%) with normal and restricted late attention", pct,
              "alternate wins across titles", correct[:, [0, 2]].sum(0))
        if arm == 6:
            assert tokens[str(r["draft_ids"][j, arm, 0])] == " Jane"
            np.testing.assert_allclose(pct, [98.290, .00563], atol=.0005)
            np.testing.assert_array_equal(correct[:, [0, 2]].sum(0), [19, 0])


if __name__ == "__main__":
    main()
