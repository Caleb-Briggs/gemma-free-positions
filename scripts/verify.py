"""Verify data integrity and recompute the saved-data analyses, no network or decoder."""

from pathlib import Path
import hashlib
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def verify():
    if not __debug__:
        raise RuntimeError("Run without -O to enable consistency checks")
    listed = set()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        h, rel = line.split("  ", 1)
        p = ROOT / rel
        assert p.resolve().is_relative_to(ROOT / "data")
        assert hashlib.sha256(p.read_bytes()).hexdigest() == h, rel
        listed.add(p)
    assert listed == {
        p
        for p in (ROOT / "data").rglob("*")
        if p.is_file() and not p.name.startswith(".")
    }
    print(len(listed), "data files pass SHA-256")
    for name in [
        "populations",
        "readers",
        "switch",
        "cases",
        "titles",
        "positions",
        "later",
    ]:
        p = ROOT / "scripts" / f"{name}.py"
        run = subprocess.run(
            [sys.executable, str(p)], capture_output=True, text=True, cwd=ROOT
        )
        if run.returncode:
            print(run.stdout, run.stderr)
            run.check_returncode()
        print(f"Passed {p.name} ({len(run.stdout.splitlines())} output lines)")


if __name__ == "__main__":
    verify()
