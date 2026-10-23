#!/usr/bin/env python3
"""Fetch and verify the pinned upstream benchmark releases.

Upstream data is not committed to this repository. It is fetched from the
canonical release URLs and checked against recorded SHA-256 digests, which pins
provenance more precisely than a copy would: a silent upstream revision changes
the digest and is caught here rather than surfacing later as an unexplained
change in results.

    python scripts/fetch_upstream.py            # fetch and verify
    python scripts/fetch_upstream.py --record   # re-record digests (deliberate re-pin only)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "upstream"
DIGESTS = ROOT / "data" / "upstream_digests.json"

SOURCES = {
    "bigcodebench-hard-v0.1.4.parquet": {
        "url": "https://huggingface.co/datasets/bigcode/bigcodebench-hard/resolve/main/data/v0.1.4-00000-of-00001.parquet",
        "licence": "Apache-2.0",
        "cite": "Zhuo et al., BigCodeBench, arXiv:2406.15877",
    },
    "bigcodebench-full-v0.1.4.parquet": {
        "url": "https://huggingface.co/datasets/bigcode/bigcodebench/resolve/main/data/v0.1.4-00000-of-00001.parquet",
        "licence": "Apache-2.0",
        "cite": "Zhuo et al., BigCodeBench, arXiv:2406.15877",
    },
    "HumanEvalPlus-v0.1.10.jsonl.gz": {
        "url": "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz",
        "licence": "Apache-2.0 (+ MIT upstream, OpenAI HumanEval)",
        "cite": "Liu et al., EvalPlus, NeurIPS 2023",
    },
    "MbppPlus-v0.2.0.jsonl.gz": {
        "url": "https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz",
        "licence": "Apache-2.0 (+ CC-BY-4.0 upstream, MBPP)",
        "cite": "Austin et al., MBPP, arXiv:2108.07732",
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--record", action="store_true", help="rewrite the digest file")
    args = ap.parse_args()

    DEST.mkdir(parents=True, exist_ok=True)
    known = json.loads(DIGESTS.read_text()) if DIGESTS.exists() else {}
    recorded: dict[str, dict] = {}
    ok = True

    for name, meta in SOURCES.items():
        path = DEST / name
        if not path.exists():
            print(f"  downloading {name} ...")
            urllib.request.urlretrieve(meta["url"], path)  # noqa: S310 (pinned https)
        digest = sha256(path)
        recorded[name] = {**meta, "sha256": digest, "bytes": path.stat().st_size}

        expected = known.get(name, {}).get("sha256")
        if args.record or expected is None:
            print(f"  [REC ] {name}  {digest[:16]}...")
        elif expected == digest:
            print(f"  [ OK ] {name}  {digest[:16]}...")
        else:
            ok = False
            print(f"  [FAIL] {name}\n         expected {expected}\n         got      {digest}")
            print("         Upstream changed. Do NOT proceed: re-pin deliberately")
            print("         with --record and re-run the splits, or restore the pinned copy.")

    if args.record or not DIGESTS.exists():
        DIGESTS.write_text(json.dumps(recorded, indent=2, sort_keys=True))
        print(f"\n  digests written to {DIGESTS.relative_to(ROOT)}")

    print("\n" + ("PASS -- upstream matches the pinned digests" if ok else "FAIL -- upstream drift detected"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
