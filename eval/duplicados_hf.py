# ruff: noqa: E501  (report lines)
"""Near-duplicates between the public train and test splits (reviewer 1).

    uv run python eval/duplicados_hf.py

For every clip of the public dataset, three frames (25, 50, 75 % of its length) are reduced to a
64-bit difference hash (9 x 8 greyscale, horizontal gradient sign). A test clip is a
near-duplicate of a train clip when, for at least two of its three frames, some train frame is
within ``--bits`` Hamming bits. Prints how many test clips have a near-duplicate in train (and in
val), by class. Third-party clips: numbers only. No API calls.
"""

from __future__ import annotations

import argparse
from collections import Counter

import cv2
import numpy as np

from surfread.eval_hf import list_clips, load_eval_config


def dhash(img: np.ndarray) -> int:
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def hashes(path: object) -> list[int]:
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for q in (0.25, 0.5, 0.75):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(q * n) - 1))
        ok, img = cap.read()
        if ok:
            out.append(dhash(img))
    cap.release()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bits", type=int, default=6)
    args = ap.parse_args(argv)
    cfg = load_eval_config()
    clips = {s: list_clips(cfg["root"], [s]) for s in ("train", "val", "test")}
    h = {s: [(c, hashes(p)) for _, c, p in clips[s]] for s in clips}
    pool = {
        s: np.array([x for _, hs in h[s] for x in hs], dtype=np.uint64) for s in ("train", "val")
    }

    def near(x: int, arr: np.ndarray) -> bool:
        d = np.bitwise_xor(arr, np.uint64(x))
        return bool((np.array([bin(int(v)).count("1") for v in d]) <= args.bits).any())

    for ref in ("train", "val"):
        dup = Counter()
        tot = Counter()
        for c, hs in h["test"]:
            tot[c] += 1
            if sum(near(x, pool[ref]) for x in hs) >= 2:
                dup[c] += 1
        n_dup = sum(dup.values())
        print(f"test clips with a near-duplicate in {ref}: {n_dup} of {sum(tot.values())} "
              f"({100 * n_dup / sum(tot.values()):.0f} %) · " + ", ".join(f"{c} {dup[c]}/{tot[c]}" for c in sorted(tot)))  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
