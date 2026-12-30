"""Milan, H25 synthetic positions and college controls. No model or tokenizer needed."""

from pathlib import Path
import json
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"


def read(p):
    return json.loads(p.read_text())


def milan():
    root = DATA / "milan"
    z = read(root / "milan.json")
    print("Position, token, H57 winner and rank of final favorite")
    for item in z["rows"]:
        if item["t"] in (29, 30, 31, 32, 33, 39):
            print(
                item["t"], repr(item["token"]), repr(item["lens"][0]), item["rank"][0]
            )
    for item in z["movement"]:
        print(item["tag"], item["lens"], round(item["prob"][0], 3))
    first = read(root / "cross-fixed.json")["trials"]
    second = read(root / "cross.json")["trials"]
    print("No change, fixed weights, live weights, pre-softmax ban")

    def match(mode):
        return next(
            x["p"][-1]
            for x in second
            if x["mode"] == mode
            and not x["up_to_hyphen"]
            and len(x["hyphen_to_from"]) == 3
        )

    results = [first[0]["p"][-1], first[2]["p"][-1], match("omit value"), match("ban")]
    np.testing.assert_allclose(results, [0.52633, 0.33334, 0.3489, 0.3943], atol=0.0001)
    print(results)
    vals = {
        tuple(row["visible"]): row["p"]
        for row in read(root / "visibility.json")["results"]
    }
    for s in [
        ("AU", "AUH", "AUHT"),
        ("A", "AH", "AHT"),
        ("", "H", "HT"),
        ("U", "UH", "UHT"),
        ("", "", ""),
        ("U", "U", "U"),
        ("U", "H", "T"),
        ("U", "UH", "T"),
    ]:
        print(
            s, "percent", np.round(100 * np.array([vals[s[:k]] for k in (1, 2, 3)]), 5)
        )


def delta():
    T = DATA / "delta"
    words = read(T / "leaders.json")

    def count(ids):
        return np.apply_along_axis(
            lambda a: len({words[str(i)].strip().lower() for i in a}), -1, ids
        )

    for run in ("cut", "cut2", "cut3"):
        z = np.load(T / f"{run}.npz")
        ctx = read(T / f"{run}-context.json")
        print(run, ctx["modes"])
        ids = z["positive"][..., 0]
        n = count(ids)
        for label, a in zip(ctx["labels"], n.mean(0)):
            print(label, a.round(4))
    z = np.load(T / "receiver.npz")
    assert list(z["rows"]) == ctx["rows"]
    assert np.array_equal(
        z["negative"], np.load(T / "copy-heads.npz")["coef"][25:57, :, 0] < 0
    )
    choices = z["positive"][..., 0]
    assert np.array_equal(ids[:, 2, 5], choices[:, 0]) and np.array_equal(
        ids[:, 2, 0], choices[:, 4]
    )
    assert np.all(choices[:, :, 0] == choices[:, 0:1, 0])
    counts = count(choices)
    assert np.array_equal(counts, read(T / "summary.json")["counts"])
    print(z["modes"])
    print("Distinct decoded", counts.mean(0))
    print(
        "Distinct raw IDs",
        np.apply_along_axis(lambda a: len(set(a)), -1, choices).mean(0),
    )
    print("Fraction matching normal top ID", (choices == choices[:, 0:1]).mean((0, 2)))
    for mode, x in zip(z["modes"], counts.T):
        print(
            "Normal diversity vs",
            mode,
            "greater/equal/less",
            *[int(f(counts[:, 0], x).sum()) for f in (np.greater, np.equal, np.less)],
        )


def cities():
    T = DATA / "apostrophes"
    z = np.load(T / "cities.npz")
    u = read(T / "summary.json")
    names = list(z["names"])
    cities = list(read(T / "design.json")["probe"])
    idx = [names.index(k) for k in cities]
    targets = list(z["target"])
    x = z["readouts"][idx, 1]
    assert z["first_max_change"] == 0 and len(np.unique(z["answer"])) == 1
    print("Apostrophe final token p, min across 21 contexts", z["p"].min(0))
    for label, rows in u["prefixes"].items():
        correct = top = 0
        for city, target, r, best, vocab_rank in rows:
            j = targets.index(target)
            i = cities.index(city)
            assert 1 + sum(x[:, j] > x[i, j]) == r and cities[x[:, j].argmax()] == best
            assert z["rank"][idx[i], 1, j] == vocab_rank
            correct += int(r == 1)
            top += int(vocab_rank <= 6)
        print(
            label,
            "out of",
            len(rows),
            "matching city ranks first",
            correct,
            "top six vocabulary",
            top,
        )
    v = read(T / "vocab.json")
    for name, ids in zip(names, z["leaders"][:, 1]):
        print(name, [v[str(k)] for k in ids[:6]])


if __name__ == "__main__":
    milan()
    delta()
    cities()
