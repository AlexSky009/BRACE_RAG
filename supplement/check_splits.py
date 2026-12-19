"""Compare locally reconstructed split files with the reference SHA-256 hashes."""
import hashlib
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
candidates = [
    here / "dataset_split_manifest.json",
    here.parent / "01_Recombined_Datasets" / "dataset_split_manifest.json",
]
reference = next((p for p in candidates if p.exists()), candidates[0])
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent / "01_Recombined_Datasets"
for name, expected in json.loads(reference.read_text(encoding="utf-8"))["sha256_checksums"].items():
    digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    if digest != expected:
        raise SystemExit(f"Checksum mismatch for {name}")
    print(f"{name}: OK")
