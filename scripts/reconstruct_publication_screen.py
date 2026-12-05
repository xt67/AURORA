"""Reconstruct AURORA image selection from authorized local copies of the NLM PNGs."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

from src.study.selection import propose_split


def digest_rows(lines):
    return hashlib.sha256("".join(sorted(lines)).encode("utf-8")).hexdigest()


def reconstruct(root):
    rows = {}
    codes = {}
    for cohort, prefix in (("montgomery", "MCUCXR_"), ("shenzhen", "CHNCXR_")):
        for path in sorted((root / cohort).glob(prefix + "*.png")):
            data = path.read_bytes()
            pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
            thumb = cv2.resize(pixels, (32, 32), interpolation=cv2.INTER_AREA)
            block = cv2.dct(thumb.astype(np.float32))[:8, :8]
            bits = np.packbits(block > np.median(block)).tobytes()
            codes[path.name] = int.from_bytes(bits, "big")
            rows[path.name] = dict(filename=path.name, source_cohort=cohort,
                                   label_inferred={"0": "normal", "1": "tuberculosis"}[path.stem[-1]],
                                   sha256=hashlib.sha256(data).hexdigest())
    corpus = digest_rows(f"{name},{r['sha256']}\n" for name, r in rows.items())
    if corpus != "7354fde79a4a3df04b48e590a788cb9e3e3787a2869e175e8ba51f79c8b2db2c":
        raise ValueError("Input files differ from the frozen 800-image study inventory")
    pairs = []
    excluded = set()
    for left, right in itertools.combinations(sorted(rows), 2):
        distance = (codes[left] ^ codes[right]).bit_count()
        if distance <= 6:
            pairs.append(f"{left},{right},{distance}\n")
            excluded.update((left, right))
    if digest_rows(pairs) != "6628c03b276b7a59f5ec659f13edc52f582eb496fbe169b5896dcf76081461c5":
        raise ValueError("Reconstruction differs from the archived candidate pairs or distances")
    return propose_split([row for name, row in rows.items() if name not in excluded], seed=42)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Parent of montgomery and shenzhen PNG directories")
    parser.add_argument("output", type=Path, help="New local JSON file for reconstructed split")
    args = parser.parse_args()
    manifest = reconstruct(args.root)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
    print("Verified the original corpus and candidate pairs. Wrote the reconstructed study split.")
