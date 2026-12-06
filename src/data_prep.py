"""Download WMT16 EN-TR and create the fixed 100-sentence evaluation sample."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd
import sacrebleu

from . import config


def _read_lines(path: str | Path) -> list[str]:
    with open(path, encoding="utf-8") as fh:
        return [line.rstrip("\n") for line in fh]


def download_and_sample() -> list[dict]:
    """Download the official WMT16 test set and draw a reproducible sample.

    The sample indices are chosen once with ``random.Random(42).sample`` on
    every call, so the result is deterministic but no JSON file is read back as
    a cache.  The files in ``data/`` are outputs of this function, not inputs.
    """
    files = sacrebleu.download_test_set(config.DATASET_NAME, config.LANGPAIR)
    # download_test_set returns [src, ref, optional metadata files]
    src_path, ref_path = files[0], files[1]
    meta_paths = files[2:]

    sources = _read_lines(src_path)
    references = _read_lines(ref_path)
    n = min(len(sources), len(references))
    sources, references = sources[:n], references[:n]

    # Extra metadata is useful for describing the sample (genre/original language).
    docids = _read_lines(meta_paths[0]) if len(meta_paths) > 0 else [""] * n
    genres = _read_lines(meta_paths[1]) if len(meta_paths) > 1 else [""] * n
    origlangs = _read_lines(meta_paths[2]) if len(meta_paths) > 2 else [""] * n

    rng = random.Random(config.SAMPLE_SEED)
    indices = sorted(rng.sample(range(n), config.SAMPLE_SIZE))

    pairs = []
    for new_id, idx in enumerate(indices):
        pairs.append(
            {
                "id": new_id,
                "wmt16_index": idx,
                "docid": docids[idx] if idx < len(docids) else "",
                "genre": genres[idx] if idx < len(genres) else "",
                "origlang": origlangs[idx] if idx < len(origlangs) else "",
                "source": sources[idx],
                "reference": references[idx],
            }
        )

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.PAIRS_FILE, "w", encoding="utf-8") as fh:
        for pair in pairs:
            fh.write(json.dumps(pair, ensure_ascii=False) + "\n")
    config.SOURCE_FILE.write_text("\n".join(p["source"] for p in pairs) + "\n", encoding="utf-8")
    config.REFERENCE_FILE.write_text("\n".join(p["reference"] for p in pairs) + "\n", encoding="utf-8")
    pd.DataFrame(pairs).to_csv(config.METADATA_FILE, index=False, encoding="utf-8")

    print(f"Saved {len(pairs)} pairs from {n} WMT16 sentences.")
    print(f"  {config.PAIRS_FILE}")
    print(f"  {config.SOURCE_FILE}")
    print(f"  {config.REFERENCE_FILE}")
    print(f"  {config.METADATA_FILE}")
    return pairs


if __name__ == "__main__":
    download_and_sample()
