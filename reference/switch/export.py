"""Build the compact archive from original local research outputs, without model calls.

Requires a separate research checkout, including the captures and tokenizer. To
use the provided compact archive, run scripts/switch.py instead.
"""
from pathlib import Path
import hashlib
import json
import re
import sys
import numpy as np


def export(root, dest):
    from tokenizers import Tokenizer
    dest.mkdir(exist_ok=True, parents=True)
    tok = Tokenizer.from_file(str(root / "assets/models/gemma-4-31B/tokenizer.json"))
    out = root / "outputs"
    choice = out / "choice-20261228"
    pos = out / "position-use-20261220"
    sources = {}

    def load(path, fields=None):
        sources[str(path.relative_to(out))] = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.suffix == ".json":
            return json.loads(path.read_text())
        with np.load(path, allow_pickle=False) as a:
            return {k: a[k] for k in (fields or a.files)}

    def save(name, **arrays):
        np.savez_compressed(dest / name, **arrays)

    def decode(ids):
        return np.array([tok.decode([int(i)]) for i in ids])

    def outcomes(stem, fields):
        x = load(choice / (stem + ".npz"), fields.split())
        d, t = x["d"], x["t"]
        x["current"] = x.pop("ids")[d, t]
        if stem == "words":
            x["input_piece"] = decode(x["current"])
            x["predicted_piece"] = decode(x["ref"])
        save(stem, **x)
        return x

    primary = "ids d t F ref arms end_ids end_val end_gold read_ids read_rank score45"
    cross = " pair exchange_ids exchange_lp exchange_logp"
    independent = outcomes("words", primary + cross + " kind mark confidence old29 early traded read29 err59")
    native = outcomes("switch", primary + " ends dep source has rival oldshift oldmark s29 covered")
    outcomes("cause", primary + " dep covered")
    save("kl", **load(out / "switch-kl-20261229/kl.npz"))

    # Reproduce selection without storing or reconstructing the input passages.
    x = load(out / "buffer-20261221/wide/pass-1.npz", ["top", "toplp", "ids", "lens57", "mark45", "kind"])
    inputs, targets = x["ids"], x["top"][..., 0]
    word = np.zeros(int(max(inputs.max(), targets.max())) + 1, dtype=bool)
    for i in np.union1d(inputs, targets):
        word[i] = bool(re.fullmatch(r" [A-Za-z]+", tok.decode([int(i)])))
    save("screen", p=np.exp(x["toplp"][..., 0]), mark=x["mark45"], kinds=x["kind"],
         word_in=word[inputs], word_out=word[targets], top8=np.any(x["lens57"] == targets[..., None], -1))

    # Reproduce the change on a fresh prompt from the same normalized values.
    vec = {f"v{h}": load(pos / f"offersign/B{h}.npz", ["values"])["values"][[428, 829]] for h in (26, 28)}
    weights = load(choice / "cause.npz", [f"weights{h}" for h in range(29, 41)])
    save("messages", donor=np.array([428, 829]), **vec,
         fixed_gate=np.stack([weights[f"weights{h}"][:, 0] for h in range(29, 41)]))

    # The earlier exploratory donor search. Preserve failures and nulls too.
    folder = pos / "offersign"
    sig = load(folder / "design.json")
    senders, recipients = sig["rows"], sig["recv"]
    pool = dict(source_doc=[r["i"] for r in senders], source_pos=[r["j"] for r in senders],
                is_of=["of" in r["g"] for r in senders], next_is_the=[r["next"] == sig["the"] for r in senders],
                own=[r["source"] for r in recipients], answer=[r["target"] for r in recipients],
                labels=decode([r["target"] for r in recipients]),
                p1=[r["first"] for r in senders], p2=[r["second"] for r in senders],
                p_the=np.exp(load(folder / "source.npz")["chosen"][:, 0].astype(float)))
    marker = load(folder / "B45.npz")["z"].reshape(-1, len(senders))
    start = 0
    for j, r in enumerate(recipients):
        arms, outputs = sig["early"][j], sig["coming"][j]
        home = load(folder / str(j) / "answer.npz")
        mute = load(folder / str(j) / "mute.npz")
        lens = load(folder / str(j) / "lens.npz")
        pool.update({f"early{j}": arms, f"full{j}": outputs, f"z{j}": marker[start:start+len(arms)],
                     f"top{j}": home["ids"][..., 0], f"lp{j}": home["lp"][..., 0],
                     f"target{j}": home["chosen"][..., 0], f"cut{j}": mute["chosen"][..., 0],
                     f"cut_top{j}": mute["ids"][..., 0], f"lens{j}": lens["ids"][..., 0]})
        start += len(arms)
    assert start == len(marker)
    save("donors", **pool)

    # Retain 56 ordered depth sweeps and the broader H57 transfers, indexed
    # separately from the full 1,868 rows.
    a = load(choice / "trade.npz")
    fields = "d t F ref index arms the path path_ids path_logp path_lp home_ids home_logp home_lp held_rank held_ids"
    path = {k: a[k] for k in (fields + cross).split()}
    path["current"] = a["ids"][a["d"], a["t"]]
    path["answers"] = decode(a["ref"][a["the"]])
    path["prev"] = decode(a["ids"][a["d"][a["the"]], a["t"][a["the"]] - 1])
    early = load(choice / "followwork.npz", ["arms", "d", "t", "offset", "kl"])
    assert np.array_equal(early["d"][:5], a["d"][a["the"][:5]])
    assert np.array_equal(early["t"][:5], a["t"][a["the"][:5]])
    assert early["arms"][1] == "pair"
    path["kl_five"] = early["kl"][early["offset"][:5], 1]
    save("trade", **path)

    # Same prompt, two different ways of withholding late help.
    private = {k.removeprefix("private_"): v for k, v in a.items() if k.startswith("private_")}
    for tag in ("advance", "notice"):
        design = load(pos / tag / "design.json")
        r = design["rows"][13]
        assert (r["d"], r["j"], r["t"], r["words"][0]) == ("B37", 124, 125, 29119)
        private[tag + "_labels"] = design["labels"]
        if tag == "advance":
            assert r["forecast"][3][:2] == [14, 6761]
            private["candidates"] = r["forecast"]
        for mode in ("native", "muted"):
            vals = load(pos / tag / (mode + ".npz"))
            name = tag + "_" + mode
            private[name + "_logp"] = vals["chosen"][13, :, 0]
            private[name + "_top"] = vals["ids"][13, :, 0]
    save("pirates", **private)

    # Full signed activations and writes across distinct input windows.
    cols = ("g", "u", "h", "w")
    table = []
    for n in "BA":
        v = load(out / f"trust-20261229/natural-{n}.npz")
        j = v["neurons"].tolist().index(6761)
        table.append(dict(ids=v["ids"], **{k: v[k][:, :, j] for k in cols}))
    table.append(load(out / "6761-20261229/extra.npz"))
    ids = np.concatenate([v["ids"] for v in table])
    assert len(np.unique(ids, axis=0)) == 880
    acts = {k: np.concatenate([v[k] for v in table]) for k in cols}
    rr, tt = np.unravel_index(np.argsort(-acts["h"][:, 1:], axis=None)[:40], (880, 127))
    save("activations", **acts, top_pos=np.column_stack((rr, tt + 1)), tokens=decode(ids[rr, tt + 1]))
    (dest / "inputs.json").write_text(json.dumps(sources, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
