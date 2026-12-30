"""Generate or verify SHA-256 manifest.json for the PC-2255 repository."""

from __future__ import annotations

import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _guard import enforce_no_optimize, write_canonical_json

enforce_no_optimize()

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_PATH = os.path.join(REPO, "manifest.json")


def collect_files() -> dict[str, str]:
    files: dict[str, str] = {}
    for root, dirs, fnames in os.walk(REPO):
        # Skip .git only; reject any __pycache__ or .pyc file explicitly
        if "__pycache__" in dirs:
            raise RuntimeError(f"Forbidden __pycache__ directory found in: {root}")
        dirs[:] = sorted(d for d in dirs if d != ".git")
        for fn in sorted(fnames):
            if fn.endswith(".pyc"):
                raise RuntimeError(f"Forbidden .pyc file found: {os.path.join(root, fn)}")
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, REPO).replace(os.sep, "/")
            if rel == "manifest.json":
                continue
            h = hashlib.sha256()
            with open(full, "rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
            files[rel] = h.hexdigest()
    return dict(sorted(files.items()))


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "verify"
    current = collect_files()
    if mode == "write":
        payload = {"schema": "pc2255-manifest/1", "file_count": len(current), "files": current}
        write_canonical_json(MANIFEST_PATH, payload)
        print(f"MANIFEST WROTE: {len(current)} files")
        return
    if mode == "verify":
        if not os.path.exists(MANIFEST_PATH):
            sys.stderr.write("ERROR: manifest.json missing\n")
            raise SystemExit(1)
        stored = json.load(open(MANIFEST_PATH, encoding="utf-8"))
        if stored.get("files") != current:
            stored_f = stored.get("files", {})
            missing = sorted(set(stored_f) - set(current))
            extra = sorted(set(current) - set(stored_f))
            changed = sorted(k for k in set(stored_f) & set(current) if stored_f[k] != current[k])
            sys.stderr.write(f"ERROR: manifest mismatch missing={missing} extra={extra} changed={changed}\n")
            raise SystemExit(1)
        print(f"MANIFEST VERIFIED: {len(current)} files")
        return
    raise SystemExit(2)


if __name__ == "__main__":
    main()
