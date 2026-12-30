"""Rebuild the compact release from the original project. Not needed for reanalysis.
Pass the archive root. No model execution, no network. Deliberately whitelists fields.
The source panels and raw captures are not redistributed here.
"""

from pathlib import Path
import csv, json, shutil, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1]).resolve()
O = SRC / "outputs"
D = ROOT / "data"


def read(p):
    return json.loads(p.read_text())


def dump(p, obj):
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n")


def save(path, **kw):
    np.savez_compressed(path, **kw)


def arr(p):
    return np.load(p, allow_pickle=False)


def cp(p, q):
    if p.suffix == ".csv":
        (q / p.name).write_text(p.read_text())
    else:
        shutil.copyfile(p, q / p.name)


def csvfile(p, cols):
    with p.open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols.keys())
        w.writerows(zip(*cols.values(), strict=True))


# The 144-window population. Keep every score, even outside the selection.
B = O / "buffer-20261221"
A = O / "free-attention-20261224"
F = O / "free-20261226"
T = D / "cohort"
r = arr(F / "restart.npz")
first = arr(B / "blank-native.npz")
second = arr(B / "panel2/reading.npz")
e = [arr(A / f"early-cohort{x}.npz") for x in ("", "-panel2")]
cat = lambda k: np.concatenate([x[k] for x in e])
p, z, rank, kind, s29, cls = map(cat, ["p", "mark", "rank", "kd", "s29", "cls"])
idle = np.concatenate([arr(B / "free-reading.npz")["idle"], second["idle"]])
bos = np.concatenate([first["real-deaf|1|kl"], second["deaf"]])
all_top = np.concatenate([first["native_top"][:, :, 0], second["top"][:, :, 0]])
d, t = r["old_d"], r["old_t"]
assert np.array_equal(p[d, t], r["old_p"])
assert np.array_equal(rank[d, t], r["old_rank"])
assert p.shape == (144, 128)
save(
    T / "panels.npz",
    p=p,
    z=z,
    rank=rank + 1,
    kind=kind,
    s29=s29,
    cls=cls,
    idle=idle,
    bos_kl=bos,
    top=all_top,
    read=cat("lead"),
)
save(
    T / "restart.npz",
    doc=d,
    pos=t,
    input_id=r["old_ids"],
    names=r["names"],
    ids=r["ids"],
    lp=r["val"],
    kl=r["kl"][:, :, 0],
    tv=r["tv"][:, :, 0],
    other_available=r["canother"],
)
# Calibration covariance suffices to normalise any new gated reader. No model rows.
M = read(SRC / "workbench/free-token-release/starter/masks.json")
L = M["Late530"]
assert L == read(O / "late530-logit-lens-20261031/protocol.json")["groups"]["Late530"]
c = (
    np.load(O / "late-20261219/C-H45.npy", mmap_mode="r")[:, 16:, L]
    .reshape(-1, len(L))
    .astype("d")
)
mu = c.mean(0)
c -= mu
save(
    T / "calibration.npz",
    late=np.array(L),
    mean=mu,
    covariance=c.T @ c / len(c),
    n=len(c),
)
dump(T / "masks.json", M)
dump(T / "calibration-rows.json", read(O / "late-20261219/fresh.json")["rows"])

# 76 passages and separate 380-window held-out intervention.
T = D / "rank"
P = O / "late-picture-20261219"
R = O / "position-use-20261220"
a = arr(P / "new/encounters.npz")
docs, pos = np.where(np.broadcast_to(np.arange(128) >= 16, (76, 128)))
info = read(P / "new/selection.json")["cases"]
w = arr(R / "picture/out.npz")
modes = read(R / "picture/design.json")["modes"]
score = arr(R / "picture/B45.npz")["score"]
cols = dict(
    doc=docs,
    pos=pos,
    archive=[info[i]["i"] for i in docs],
    p=np.exp(a["lp"][docs, pos, 0]),
    winner=a["ids"][docs, pos, 0],
    z=score[docs, pos],
    p_muted=np.exp(w["chosen"][docs, pos, modes.index("self"), 0]),
)
for layer, name in zip(
    ["rank57", "rank58", "rank59", "rank57_with_norm"],
    ["direct", "H58", "H59", "unmasked"],
):
    q = arr(P / f"new/wider/{name}.npz")
    cols[layer] = q["rank"][docs, pos]
    assert np.array_equal(cols[layer] == 1, q["ids"][docs, pos, 0] == cols["winner"])
csvfile(T / "discovery.csv", cols)
cp(P / "figures/h57-h59-median-rank.csv", T)
H = R / "heard"
rank = arr(H / "rank.npz")["rank"]
docs, pos = np.where(rank > 0)


def pick(f, k):
    return arr(H / (f + ".npz"))[k][docs, pos]


info = read(R / "heard-plan.json")["inputs"]
csvfile(
    T / "holdout.csv",
    dict(
        doc=docs,
        pos=pos,
        archive=[info[i]["archive"] for i in docs],
        p=np.exp(pick("native", "lp")[:, 0]),
        winner=pick("native", "ids")[:, 0],
        rank57=rank[docs, pos],
        z=pick("B45", "z"),
        s29=pick("B29", "r"),
        p_muted=np.exp(pick("muted", "chosen")[:, 0]),
        winner_muted=pick("muted", "ids")[:, 0],
    ),
)
for file in ["composition-plan.json", "composition-holdout.json", "rescue-plan.json"]:
    cp(R / file, T)
cp(H / "rescue.json", T)
q = arr(H / "rescue.npz")
save(
    T / "rescue.npz",
    doc=q["d"],
    pos=q["t"],
    ids=q["ids"],
    lp=q["lp"],
    target_ids=q["words"],
    target_lp=q["chosen"],
    available=q["available"],
    other=q["other"],
)

# Local attribution and intervention tests.
T = D / "gates"
G = O / "four-gates-20261228"
for file in [
    "summary.json",
    "first-by-neuron.csv",
    "original-six.csv",
    "batman.json",
    "four-test.npz",
]:
    cp(G / file, T)
cp(P / "carried/spec.json", T)
ix = np.where(arr(P / "inside/top.npz")["live"].ravel())[0]
idx = np.searchsorted(ix, np.arange(48 * 128).reshape(48, 128)[:, 16:].ravel())
a = arr(P / "inside/top.npz")
save(
    T / "compared.npz",
    ids=np.stack([arr(G / f"moves-{h}.npz")["ids"][: 48 * 112] for h in range(45, 60)]),
    winner=a["ids"][:48, 16:, 0].ravel(),
    p=np.exp(a["v"][:48, 16:, 0]).ravel(),
    read=arr(P / "inside/thought57.npz")["positive"][idx],
)
q = arr(O / "four-firings-20261229/test.npz")
save(
    T / "joint.npz",
    **{
        k: q[k]
        for k in [
            "d",
            "t",
            "conditions",
            "act52",
            "act53",
            "act55",
            "act56",
            "top",
            "prob",
            "kl",
            "lpfav",
            "read",
            "rank",
        ]
    },
)

# H57 diversity. Store raw IDs, exact per-token decoding, edge weights and masks.
T = D / "delta"
from tokenizers import Tokenizer

tok = Tokenizer.from_file(str(SRC / "assets/models/gemma-4-31B/tokenizer.json"))
seen = []
for n in ["cut", "cut2", "cut3"]:
    cp(A / f"{n}-context.json", T)
    u = arr(A / f"{n}-work.npz")
    save(
        T / f"{n}.npz",
        positive=u["positive"],
        blind=u["blind"],
        mean_mass=u["att"][..., 1:].astype("f").mean(-1),
    )
    seen.append(u["positive"][..., 0].ravel())
v = O / "delta-kv-20261229"
cp(v / "summary.json", T)
q = arr(v / "result.npz")
save(T / "receiver.npz", **{k: q[k] for k in q.files})
seen.append(q["positive"][..., 0].ravel())
cp(B / "copy-heads.npz", T)
dump(
    T / "leaders.json",
    {int(i): tok.decode([int(i)]) for i in np.unique(np.concatenate(seen))},
)

T = D / "milan"
for f in (O / "milan-20261226").glob("*.json"):
    cp(f, T)
cp(O / "hyphen-20261228/visibility.json", T)

T = D / "apostrophes"
city = O / "college-cities-20261229"
cp(city / "summary.json", T)
g = read(city / "design.json")
dump(T / "design.json", {k: g[k] for k in ["cities", "probe"]})
cp(next((SRC / "tmp").glob("apostrophe-tokens.*/tokens.json")), T)
q = arr(city / "city.npz")
z = q["logits"]
target = sorted(
    set(
        [a[1] for lst in read(city / "summary.json")["prefixes"].values() for a in lst]
        + ["Whitman", "gold", "Sewanee", "Furman", "Emory", "Mercer", "Berry"]
    )
)
ids = np.array([tok.encode(" " + s, add_special_tokens=False).ids[0] for s in target])
leaders = np.argsort(-z, axis=-1)[..., :12]
ranks = np.stack([1 + (z > z[..., i, None]).sum(-1) for i in ids], axis=-1)
save(
    T / "cities.npz",
    **{k: q[k] for k in ["names", "at", "answer", "p"]},
    target=target,
    ids=ids,
    readouts=z[..., ids],
    rank=ranks,
    leaders=leaders,
    first_max_change=np.max(abs(z[:, 0] - z[0, 0])),
)
dump(
    T / "vocab.json",
    {int(i): tok.decode([int(i)]) for i in np.unique(np.r_[ids, leaders.ravel()])},
)
# Historical J conventions and held-out checks.
T = D / "lens"
W = SRC / "workbench/free-token-release"
cp(W / "reader-comparison.npz", T)
cp(W / "starter/fit.json", T)
s = arr(W / "starter/positions48.npz")
u = arr(W / "reader-comparison.npz")
save(
    T / "paired.npz",
    **{k: s[k][u["doc"], u["pos"]] for k in ["jlens45", "jlens57", "top", "deaf"]},
)
J = O / "jlens-reader-comparison-20261102"
for k in ["reader-overlap", "summary"]:
    cp(J / (k + ".json"), T)
cfg = read(J / "protocol.json")
dump(
    T / "reader-protocol.json",
    {
        k: cfg[k]
        for k in [
            "selection",
            "entrances",
            "supports",
            "reader_definitions",
            "source_definitions",
            "norm_policy",
            "position",
            "ranking",
            "output_centering",
            "later_masks",
        ]
    },
)
J = O / "jlens-readout-fidelity-20261101"
for k in [
    "natural-population-rank-fidelity",
    "natural-norm53-control",
    "protocol",
    "population-ranking-protocol",
]:
    cp(J / (k + ".json"), T)

J = O / "jlens-reader-comparison-20261102"
cfg = read(J / "protocol.json")
dump(T / "conditions.json", cfg["conditions"])
for layer in [30, 45]:
    z = arr(J / f"H{layer}-readouts.npz")
    save(
        T / f"variants-H{layer}.npz",
        **{k: z[k] for k in z if k not in {"source_vectors", "mu_nonNorm"}},
    )

# Reference only. Preserve the historical estimator and edge-edit code.
import ast

source = {
    "cohort": {
        "24-free-attention/early_writes": "cohort",
        "26-free/restart": "points seed run",
        "26-free/engine": "parts single measure",
    },
    "gates": {
        "19-late-picture/habit": "axis_C",
        "19-late-picture/occasions": "summarize",
        "19-late-picture/carried": "paths use run",
        "29-four-firings/replay": "design attention fit_native mlp scores",
    },
    "rank": {
        "19-late-picture/wider_lens": "measure",
        "20-position-use/heard": "step",
        "20-position-use/rescue_panel": "masks_one",
        "20-position-use/rescue": "reading",
        "20-position-use/composition": "breakdown",
    },
    "delta": {
        "19-late-again/spare": "templates",
        "19-late-again/several": "passages",
        "24-free-attention/fillers_cut": "blind_table run",
        "29-delta-kv/check": "advance",
        "29-delta-kv/read": "cosines",
        "21-buffer/copy_heads": "*",
    },
    "milan": {
        "26-milan/cross_fixed": "run",
        "26-milan/cross": "run",
        "28-hyphen/visibility": "cases sources run",
    },
    "apostrophes": {
        "21-buffer/kinds_bands": "build",
        "29-college-cities/analysis": "*",
    },
}
for dest, files in source.items():
    blocks = [
        f"# {dest.capitalize()} method excerpts",
        "These original computations depend on the research archive. Read them as a specification. Run the standalone scripts in this repository for the saved measurements.",
    ]
    for key, funcs in files.items():
        rel = f"research/2026-12-{key}.py"
        text = (SRC / rel).read_text()
        found = {
            f.name: ast.get_source_segment(text, f)
            for f in ast.parse(text).body
            if isinstance(f, ast.FunctionDef)
        }
        body = text if funcs == "*" else "\n\n".join(found[k] for k in funcs.split())
        blocks.extend(["## " + rel, "```python\n" + body.rstrip() + "\n```"])
    (ROOT / "reference" / f"{dest}.md").write_text("\n\n".join(blocks) + "\n")
