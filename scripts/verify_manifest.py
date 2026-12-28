"""Verify the example archive using only the Python standard library."""
from pathlib import Path
import argparse
import csv
import re
import tomllib
from image_store import image_bytes
import hashlib
import json


def verify_metadata(root, version):
    package = tomllib.loads((root / "pyproject.toml").read_text("utf-8"))["project"]
    metadata = json.loads((root / "data/metadata.json").read_text("utf-8"))
    citation = (root / "CITATION.cff").read_text("utf-8")
    module = (root / "src/dmegan_examples/__init__.py").read_text("utf8")
    if (f'__version__ = "{version}"' not in module or
            version != package["version"] or version != metadata["version"]
            or not re.search(r"^version: " + re.escape(version) + r"$", citation, re.MULTILINE)):
        raise ValueError("Inconsistent software version across the release")
    generator = json.loads((root / "configs/inference.json").read_text("utf-8"))
    checkpoint = metadata["checkpoint"]
    if generator["selected_epoch"] != checkpoint["selected_epoch"]:
        raise ValueError("Conflicting inference epoch labels")
    parts = root / "data/checkpoint"
    index = json.loads((parts / "selected_generator.pt.parts.json").read_text("utf-8"))
    combined = hashlib.sha256()
    for part in index["parts"]:
        path = (parts / part["file"]).resolve()
        if path.parent != parts.resolve():
            raise ValueError("Invalid checkpoint part name")
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != part["sha256"] or len(payload) != part["bytes"]:
            raise ValueError(f"Checkpoint part mismatch: {path.name}")
        combined.update(payload)
    if combined.hexdigest() != index["original_sha256"] or combined.hexdigest() != checkpoint["sha256"]:
        raise ValueError("Assembled checkpoint mismatch")
    with (root / "data/image_index.csv").open("r", encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))
    if len(rows) != 612 or len({r["file"] for r in rows}) != 612:
        raise ValueError("Expected 612 unique image paths")
    for row in rows:
        path = (root / row["file"]).resolve()
        if not path.is_relative_to(root / "data") or hashlib.sha256(image_bytes(root, row)).hexdigest() != row["sha256"]:
            raise ValueError(f"Image index mismatch: {row['file']}")
        if row["group"] == "dmegan" and row["source_population"] != "epoch270_final_export":
            raise ValueError("Unexpected checkpoint attribution in the retained image index")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("."))
    root = parser.parse_args().root.resolve()
    manifest = json.loads((root / "MANIFEST.json").read_text("utf-8"))
    if not manifest["files"] or len({r["path"] for r in manifest["files"]}) != len(manifest["files"]):
        raise ValueError("Empty manifest or repeated paths")
    for record in manifest["files"]:
        path = (root / record["path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Invalid or missing manifest file: {record['path']}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            prefix = stream.read(100)
            if prefix.startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise ValueError(f"LFS pointer in place of payload: {record['path']}")
            stream.seek(0)
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if path.stat().st_size != record["bytes"] or digest.hexdigest() != record["sha256"]:
            raise ValueError(f"Checksum mismatch: {record['path']}")
    verify_metadata(root, manifest["version"])
    print(f"PASS: {len(manifest['files'])} files verified")


if __name__ == "__main__":
    main()
