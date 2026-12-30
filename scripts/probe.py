"""H45 score from four BF16 rows and gains. No model instance or network."""

import argparse, hashlib, json
import numpy as np
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
GATES = [(52, 19570), (53, 14362), (55, 10521), (56, 3193)]


def load_rows(path, idx):
    h = hashlib.sha256((path / "config.json").read_bytes()).hexdigest()
    if (
        h
        != json.loads((DATA / "lens/fit.json").read_text())["protocol"][
            "model_config_sha256"
        ]
    ):
        raise ValueError("Check the base model revision")
    mapping = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def read(layer, key, row):
        name = f"model.language_model.layers.{layer}.{key}.weight"
        file = (path / mapping[name]).resolve()
        with file.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if n > 100000000:
                raise ValueError(file)
            spec = json.loads(f.read(n))[name]
            assert spec["dtype"] == "BF16" and spec["shape"][-1] == 5376
            assert 0 <= row < int(np.prod(spec["shape"][:-1]))
            f.seek(8 + n + spec["data_offsets"][0] + row * 5376 * 2)
            b = np.frombuffer(f.read(5376 * 2), dtype="<u2")
            return (b.astype("uint32") << 16).view("float32")[idx]

    return np.stack(
        [
            read(h, "mlp.gate_proj", j) * read(h, "pre_feedforward_layernorm", 0)
            for h, j in GATES
        ]
    )


def fit(weights, cov):
    w = weights / np.sqrt(np.diag(weights @ cov @ weights.T))[:, None]
    mean = w.mean(0)
    u = mean / np.sqrt(mean @ cov @ mean)
    return u, cov @ u


def probe(path):
    data = np.load(DATA / "cohort/calibration.npz")
    idx, mu, cov = [data[k] for k in ("late", "mean", "covariance")]
    u, edit = fit(load_rows(path, idx), cov)

    def score(x):
        if x.shape[-1] != 5376:
            raise ValueError("Expected full H45 states")
        return (x[..., idx] - mu) @ u

    return score, idx, edit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument(
        "--examples", type=Path, help="examples.npz from the companion dataset"
    )
    p.add_argument("--input", type=Path, help="optional .npy of H45 states [...,5376]")
    args = p.parse_args()
    score, idx, edit = probe(args.model)
    if args.examples:
        e = np.load(args.examples)
        ref = np.load(DATA / "cohort/panels.npz")["z"][e["doc"], e["pos"]]
        got = score(e["H45"])
        print("max score error", abs(got - ref).max())
        np.testing.assert_allclose(got, ref, atol=0.005)
        x = e["H45"].astype(float)
        x[..., idx] -= 4 * edit
        np.testing.assert_allclose(score(x), got - 4, atol=0.0001)
    if args.input:
        print(score(np.load(args.input, allow_pickle=False)))
