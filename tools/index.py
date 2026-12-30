"""Refresh data checksums and the shape/field guide after an intentional data update."""

from pathlib import Path
import csv, hashlib, json
import numpy as np

R = Path(__file__).resolve().parents[1]
D = R / "data"
out = [
    "# Data index",
    "Fields and dimensions, generated with `python tools/index.py`. Axis interpretation is in the linked study guides. Read archives with `numpy.load(path, allow_pickle=False)`. The manifest covers all data files.",
]
manifest = []
guide = {
    "cohort": "populations",
    "rank": "populations",
    "gates": "readers",
    "lens": "readers",
    "milan": "cases",
    "delta": "cases",
    "apostrophes": "cases",
}
for folder in sorted(D.iterdir()):
    if not folder.is_dir():
        continue
    name = folder.name
    out.extend([f"## {name}", f"[Study guide]({guide.get(name, name)}.md)"])
    for p in sorted(folder.rglob("*")):
        if p.name.startswith(".") or not p.is_file():
            continue
        rel = p.relative_to(R)
        manifest.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}")
        out.append(f"### [{p.name}](../{rel})")
        if p.suffix == ".npz":
            with np.load(p, allow_pickle=False) as z:
                rows = ["| Field | Shape | Type |", "|---|---|---|"]
                for k in z:
                    v = z[k]
                    rows.append(
                        f"| `{k}` | {' × '.join(map(str, v.shape)) or 'scalar'} | {v.dtype} |"
                    )
                out.append("\n".join(rows))
        if p.suffix == ".csv":
            with p.open() as f:
                reader = csv.reader(f)
                names = next(reader)
                out.append(
                    f"{sum(1 for _ in reader):,} rows. "
                    + ", ".join(f"`{k}`" for k in names)
                )
        if p.suffix == ".json":
            obj = json.loads(p.read_text())
            if isinstance(obj, dict) and len(obj) < 35:
                out.append("Keys include " + ", ".join(f"`{k}`" for k in obj))
            else:
                out.append(f"{len(obj):,} entries.")
(R / "docs/arrays.md").write_text("\n\n".join(out) + "\n")
(R / "SHA256SUMS").write_text("\n".join(manifest) + "\n")
