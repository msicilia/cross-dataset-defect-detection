"""Paired cluster-bootstrap confidence intervals over common test images.

analyze_significance.py reports seed spread (reference sampling) and, per
cell, a bootstrap over the test images of the seed-0 run. Neither gives an
interval for a difference between detectors that accounts for the test images
the detectors share. This script does, with one bootstrap design for every
statistic:

  resampling unit  For each target dataset, test images are resampled by
                   cluster. On SDNET2018 the cluster is the original photograph
                   (patch <photo>-<k>.jpg; all patches of a drawn photograph
                   enter together), because patches of one photograph are not
                   independent. On MVTec AD, VISION and KolektorSDD2 every
                   image is its own cluster. Clusters are drawn with
                   replacement, C clusters per replicate, giving an integer
                   weight per test image.
  pairing          The same B resamples of each target are applied to every
                   detector, reference bank and seed. Any difference between
                   two statistics is therefore computed replicate by replicate
                   on identical test images and its interval is a paired one.
  statistic        For each replicate, every cell's weighted AUROC is computed
                   (Mann-Whitney with mid-ranks for ties, weights multiply
                   both classes) and averaged over the seeds of the main run,
                   then the gaps of Eq. (3) are formed from the cell values.
  intervals        95% percentile intervals over the B replicates. Two
                   variants: `test` keeps the seed set fixed (test-image
                   sampling only), `test_seed` also draws the seeds with
                   replacement in each replicate (test images and reference
                   sampling together).

Reported, with point estimate, bootstrap standard error and both intervals:
  gaps            full-matrix gap, VISION-free gap and KolektorSDD2 external
                  gap of every reference-based detector and DINOv2 backbone;
  differences     paired differences of the full and VISION-free gaps between
                  reference-based detectors and between backbones, with
                  whether the interval excludes zero;
  cells           seed-averaged AUROC of every cell, with whether its interval
                  lies wholly below 0.5 (an inversion supported at the 95%
                  level) and whether the point estimate is below 0.485 (the
                  paper's descriptive cut).

Replicates are generated per target from a generator seeded with
zlib.crc32("bootstrap/<target>"), so the intervals do not depend on which
detectors are analysed.

Usage:  python analyze_bootstrap.py [--boot 2000] [--raw DIR] [--output FILE]
Output: results/bootstrap.json
"""
from __future__ import annotations

import argparse
import re
import time
import zlib
from itertools import combinations
from pathlib import Path

import numpy as np

import config as cfg
from analyze_significance import (BACKBONES, REFERENCE_BASED, REFERENCE_FREE,
                                  write_json)

VISION_FREE = ["sdnet", "mvtec"]
EXTERNAL = "ksdd2"
INVERSION_CUT = 0.485
_SDNET_PATCH = re.compile(r"(\d+)-\d+(?:_\d+)?\.jpg$", re.IGNORECASE)


# ── cells ─────────────────────────────────────────────────────────────────────

def datasets_for(method: str) -> list[str]:
    # The backbone ablation was run on the benchmark only.
    return list(cfg.DATASETS) if method in BACKBONES and method not in REFERENCE_BASED \
        else list(cfg.ALL_DATASETS)


def sources_for(method: str) -> list[str]:
    return ["none"] if method in REFERENCE_FREE else datasets_for(method)


def targets_for(method: str) -> list[str]:
    return datasets_for(method)


def seeds_for(method: str) -> list[int]:
    return [0] if method in REFERENCE_FREE else list(cfg.SEEDS)


def npz_path(raw: Path, method: str, src: str, tgt: str, seed: int) -> Path:
    return raw / method / f"seed{seed}" / f"{src}__{tgt}" / "scores.npz"


def load_cell(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(path, allow_pickle=False)
    return z["scores"].astype(np.float64), z["labels"].astype(np.int64), z["paths"]


def cluster_ids(target: str, paths: np.ndarray) -> np.ndarray:
    """Integer cluster of each test image: the SDNET2018 photograph, else the image."""
    if target != "sdnet":
        return np.arange(len(paths))
    keys = []
    for p in paths:
        parts = str(p).replace("\\", "/").split("/")
        m = _SDNET_PATCH.search(parts[-1])
        if m is None:
            raise ValueError(f"not an SDNET2018 patch name: {p}")
        keys.append(f"{parts[-3]}/{m.group(1)}")   # <subset>/<photo>
    _, ids = np.unique(keys, return_inverse=True)
    return ids


# ── weighted AUROC ────────────────────────────────────────────────────────────

class CellAUROC:
    """Weighted AUROC of one cell for many weight vectors, sorted once."""

    def __init__(self, scores: np.ndarray, labels: np.ndarray):
        order = np.argsort(scores, kind="stable")
        s = scores[order]
        self.order = order
        self.y = labels[order].astype(np.float64)
        # tie groups of equal score, in ascending order
        self.starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])

    def __call__(self, weights: np.ndarray) -> np.ndarray:
        """AUROC per row of `weights` (R, n). Rows lacking a class give nan."""
        w = weights[:, self.order].astype(np.float64)
        wpos = np.add.reduceat(w * self.y, self.starts, axis=1)
        wneg = np.add.reduceat(w * (1.0 - self.y), self.starts, axis=1)
        neg_below = np.cumsum(wneg, axis=1) - wneg
        u = (wpos * (neg_below + 0.5 * wneg)).sum(axis=1)
        n_pos, n_neg = wpos.sum(axis=1), wneg.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = u / (n_pos * n_neg)
        out[(n_pos == 0) | (n_neg == 0)] = np.nan
        return out


def resample_weights(clusters: np.ndarray, n_boot: int, key: str, chunk: int):
    """Yields (R, n) integer weight blocks of a cluster bootstrap."""
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    n_clusters = int(clusters.max()) + 1
    done = 0
    while done < n_boot:
        r = min(chunk, n_boot - done)
        draws = rng.integers(0, n_clusters, size=(r, n_clusters))
        counts = np.stack([np.bincount(d, minlength=n_clusters) for d in draws])
        yield counts[:, clusters].astype(np.int32)
        done += r


# ── summaries ─────────────────────────────────────────────────────────────────

def interval(point: float, reps: np.ndarray) -> dict:
    valid = reps[~np.isnan(reps)]
    lo, hi = np.percentile(valid, [2.5, 97.5])
    return {"point": float(point), "se": float(valid.std(ddof=1)),
            "low": float(lo), "high": float(hi), "n_valid": int(len(valid))}


def gap_of(cells: dict, method: str, datasets: list[str]) -> np.ndarray:
    """Gap of Eq. (3) over `datasets` from seed-averaged cell replicates (…, B)."""
    ind = np.mean([cells[(method, d, d)] for d in datasets], axis=0)
    cro = np.mean([cells[(method, s, t)] for s in datasets for t in datasets if s != t],
                  axis=0)
    return ind - cro


def external_gap_of(cells: dict, method: str) -> np.ndarray:
    foreign = np.mean([cells[(method, s, EXTERNAL)] for s in cfg.DATASETS], axis=0)
    return cells[(method, EXTERNAL, EXTERNAL)] - foreign


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--raw", type=Path, default=cfg.RESULTS_DIR / "raw")
    ap.add_argument("--output", type=Path, default=cfg.RESULTS_DIR / "bootstrap.json")
    a = ap.parse_args()
    t0 = time.time()

    methods = REFERENCE_BASED + [b for b in BACKBONES if b not in REFERENCE_BASED] \
        + REFERENCE_FREE
    wanted = [(m, s, t, seed) for m in methods for s in sources_for(m)
              for t in targets_for(m) for seed in seeds_for(m)]
    missing = [str(npz_path(a.raw, *c)) for c in wanted if not npz_path(a.raw, *c).exists()]
    if missing:
        raise SystemExit("missing cells:\n  " + "\n  ".join(missing))

    # Test splits and clusters per target, checked identical across cells.
    split: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for m, s, t, seed in wanted:
        _, labels, paths = load_cell(npz_path(a.raw, m, s, t, seed))
        if t not in split:
            split[t] = (paths, labels)
        elif not (np.array_equal(split[t][0], paths) and np.array_equal(split[t][1], labels)):
            raise SystemExit(f"test split of {m}/{s}__{t} seed {seed} differs from others")
    clusters = {t: cluster_ids(t, split[t][0]) for t in split}

    # Per-replicate AUROC of every (method, src, tgt, seed): arrays (B,).
    per_seed: dict[tuple, np.ndarray] = {}
    point: dict[tuple, float] = {}
    for t in split:
        cells_t = [c for c in wanted if c[2] == t]
        evaluators = {c: CellAUROC(*load_cell(npz_path(a.raw, *c))[:2]) for c in cells_t}
        ones = np.ones((1, len(split[t][0])), dtype=np.int32)
        for c, ev in evaluators.items():
            point[c] = float(ev(ones)[0])
        blocks = {c: [] for c in cells_t}
        for w in resample_weights(clusters[t], a.boot, f"bootstrap/{t}", a.chunk):
            for c, ev in evaluators.items():
                blocks[c].append(ev(w))
        for c in cells_t:
            per_seed[c] = np.concatenate(blocks[c])
        print(f"  {t}: {len(cells_t)} cells, {int(clusters[t].max()) + 1} clusters, "
              f"{time.time() - t0:.0f} s")

    # Seed-averaged cell replicates: `test` (fixed seeds) and `test_seed`
    # (seeds drawn with replacement per replicate, common to all cells).
    seed_rng = np.random.default_rng(zlib.crc32(b"bootstrap/seeds"))
    seed_draw = seed_rng.integers(0, len(cfg.SEEDS), size=(a.boot, len(cfg.SEEDS)))
    cells = {"test": {}, "test_seed": {}}
    cell_point: dict[tuple, float] = {}
    for m in methods:
        for s in sources_for(m):
            for t in targets_for(m):
                stack = np.stack([per_seed[(m, s, t, seed)] for seed in seeds_for(m)])
                cells["test"][(m, s, t)] = stack.mean(axis=0)
                if m in REFERENCE_FREE:
                    cells["test_seed"][(m, s, t)] = stack.mean(axis=0)
                else:
                    cells["test_seed"][(m, s, t)] = np.take_along_axis(
                        stack, seed_draw.T, axis=0).mean(axis=0)
                cell_point[(m, s, t)] = float(np.mean(
                    [point[(m, s, t, seed)] for seed in seeds_for(m)]))

    def both(point_value: float, fn) -> dict:
        return {"point": point_value,
                "test": interval(point_value, fn(cells["test"])),
                "test_seed": interval(point_value, fn(cells["test_seed"]))}

    # Point estimates of the gaps from the unweighted cells.
    def point_gap(m, datasets):
        ind = np.mean([cell_point[(m, d, d)] for d in datasets])
        cro = np.mean([cell_point[(m, s, t)] for s in datasets for t in datasets if s != t])
        return float(ind - cro)

    gaps = {}
    for m in methods:
        if m in REFERENCE_FREE:
            continue   # no source dataset: the gap is zero by construction
        entry = {"full": both(point_gap(m, cfg.DATASETS), lambda c, m=m: gap_of(c, m, cfg.DATASETS)),
                 "vision_free": both(point_gap(m, VISION_FREE),
                                     lambda c, m=m: gap_of(c, m, VISION_FREE))}
        if EXTERNAL in targets_for(m) and m not in REFERENCE_FREE:
            ext_point = float(cell_point[(m, EXTERNAL, EXTERNAL)]
                              - np.mean([cell_point[(m, s, EXTERNAL)] for s in cfg.DATASETS]))
            entry["external"] = both(ext_point, lambda c, m=m: external_gap_of(c, m))
        gaps[m] = entry

    def diff_entry(m1, m2, datasets):
        p = point_gap(m1, datasets) - point_gap(m2, datasets)
        out = both(p, lambda c: gap_of(c, m1, datasets) - gap_of(c, m2, datasets))
        for k in ("test", "test_seed"):
            out[k]["excludes_zero"] = bool(out[k]["low"] > 0 or out[k]["high"] < 0)
        return out

    differences = {"paradigm_full": {}, "paradigm_vision_free": {},
                   "backbone_full": {}, "backbone_vision_free": {}}
    for m1, m2 in combinations(REFERENCE_BASED, 2):
        differences["paradigm_full"][f"{m1}-{m2}"] = diff_entry(m1, m2, cfg.DATASETS)
        differences["paradigm_vision_free"][f"{m1}-{m2}"] = diff_entry(m1, m2, VISION_FREE)
    for m1, m2 in combinations(BACKBONES, 2):
        differences["backbone_full"][f"{m1}-{m2}"] = diff_entry(m1, m2, cfg.DATASETS)
        differences["backbone_vision_free"][f"{m1}-{m2}"] = diff_entry(m1, m2, VISION_FREE)

    cell_out = {}
    for (m, s, t), p in cell_point.items():
        e = both(p, lambda c, k=(m, s, t): c[k])
        for k in ("test", "test_seed"):
            e[k]["below_half"] = bool(e[k]["high"] < 0.5)
        e["point_below_cut"] = bool(p < INVERSION_CUT)
        cell_out.setdefault(m, {})[f"{s}__{t}"] = e

    supported = sorted(f"{m}/{k}" for m, d in cell_out.items() for k, e in d.items()
                       if e["test"]["below_half"])
    below_cut = sorted(f"{m}/{k}" for m, d in cell_out.items() for k, e in d.items()
                       if e["point_below_cut"])

    payload = {
        "description": {
            "design": __doc__.split("Reported,")[0].strip(),
            "n_boot": a.boot, "seeds": list(cfg.SEEDS), "inversion_cut": INVERSION_CUT,
            "clusters": {t: int(clusters[t].max()) + 1 for t in clusters},
            "test_images": {t: int(len(split[t][0])) for t in split},
            "gaps": "full = Eq. (3) over the benchmark; vision_free = SDNET2018 and "
                    "MVTec AD only; external = KolektorSDD2 in-distribution minus the "
                    "mean of its three benchmark banks",
            "intervals": "95% percentile; `test` resamples test images only, "
                         "`test_seed` also resamples the seeds",
        },
        "gaps": gaps,
        "differences": differences,
        "cells": cell_out,
        "cells_below_half_at_95": supported,
        "cells_point_below_cut": below_cut,
        "n_cells_point_below_cut_not_supported": len(set(below_cut) - set(supported)),
        "runtime_s": round(time.time() - t0, 1),
    }
    write_json(a.output, payload)
    print(f"wrote {a.output} ({time.time() - t0:.0f} s)")
    for m in REFERENCE_BASED:
        g = gaps[m]["full"]
        print(f"  {m:22s} gap {g['point']:.3f}  test [{g['test']['low']:.3f}, "
              f"{g['test']['high']:.3f}]  test+seed [{g['test_seed']['low']:.3f}, "
              f"{g['test_seed']['high']:.3f}]")
    print(f"  cells below 0.485: {len(below_cut)}; of them with 95% interval below 0.5: "
          f"{len(set(below_cut) & set(supported))}")


if __name__ == "__main__":
    main()
