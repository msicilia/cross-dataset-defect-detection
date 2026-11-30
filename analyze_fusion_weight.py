"""WinCLIP+ as a function of the fusion weight (ablate_fusion_weight.py).

For each weight w:

  benchmark    per seed, over the three benchmark datasets: in-distribution
               mean AUROC (source == target), cross-dataset mean (source !=
               target) and their difference, the gap; mean and sd (ddof=1)
               over seeds.
  per_target   for every target of cfg.ALL_DATASETS, the AUROC per source bank
               (mean, sd over seeds), the own-bank AUROC, the mean over the
               foreign benchmark banks and their difference.
  cells        AUROC of every (source, target) cell, mean and sd over seeds.

With more than one seed, the benchmark gap of each w is compared with that of
w = 0.5 (the paper's WinCLIP+) by paired t-tests across seeds, Holm-corrected
over the four comparisons.

Input:  <raw>/fusion_weight/w<w>/seed<s>/<src>__<tgt>/result.json
Output: results/fusion_weight.json

Usage:
    python analyze_fusion_weight.py [--raw results/raw] [--out results/fusion_weight.json]
                                    [--seeds S ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import config as cfg
from ablate_fusion_weight import DATASETS, WEIGHTS, w_dir
from analyze_significance import holm, paired_test, sd1, write_json

REFERENCE_W = 0.5


def auroc(path: Path) -> float:
    if not path.is_file():
        raise SystemExit(f"missing result: {path}")
    return float(json.loads(path.read_text())["image_auroc"])


def summary(values) -> dict:
    values = [float(v) for v in values]
    return {"per_seed": values, "mean": float(np.mean(values)), "sd": sd1(values)}


def analyse(root: Path, seeds: list[int]) -> dict:
    bench = cfg.DATASETS
    cells = {f"{s}__{t}": [auroc(root / f"seed{seed}" / f"{s}__{t}" / "result.json")
                           for seed in seeds] for s in DATASETS for t in DATASETS}
    ind, cro = [], []
    for i in range(len(seeds)):
        ind.append(np.mean([cells[f"{d}__{d}"][i] for d in bench]))
        cro.append(np.mean([cells[f"{s}__{t}"][i] for s in bench for t in bench if s != t]))
    gap = [a - b for a, b in zip(ind, cro)]
    per_target = {}
    for t in DATASETS:
        foreign = np.mean([cells[f"{s}__{t}"] for s in bench if s != t], axis=0)
        own = np.array(cells[f"{t}__{t}"])
        per_target[t] = {"by_source": {s: summary(cells[f"{s}__{t}"]) for s in DATASETS},
                         "own_bank": summary(own), "foreign_mean": summary(foreign),
                         "own_minus_foreign": summary(own - foreign)}
    return {"benchmark": {"in_distribution": summary(ind), "cross_dataset": summary(cro),
                          "gap": summary(gap)},
            "per_target": per_target,
            "cells": {k: summary(v) for k, v in cells.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=cfg.RESULTS_DIR / "raw")
    ap.add_argument("--out", type=Path, default=cfg.RESULTS_DIR / "fusion_weight.json")
    ap.add_argument("--seeds", nargs="+", type=int, default=cfg.SEEDS)
    args = ap.parse_args()
    seeds = args.seeds

    out = {"seeds": seeds, "weights": WEIGHTS, "datasets": DATASETS,
           "benchmark_datasets": cfg.DATASETS, "reference_weight": REFERENCE_W,
           "by_weight": {}}
    print(f"{'w':>5s} {'in-dist':>8s} {'cross':>8s} {'gap':>8s} | "
          + " ".join(f"{t:>8s}" for t in DATASETS) + "  (own-bank AUROC)")
    for w in WEIGHTS:
        r = analyse(args.raw / "fusion_weight" / w_dir(w), seeds)
        out["by_weight"][str(w)] = r
        b = r["benchmark"]
        print(f"{w:5.2f} {b['in_distribution']['mean']:8.4f} {b['cross_dataset']['mean']:8.4f} "
              f"{b['gap']['mean']:8.4f} | "
              + " ".join(f"{r['per_target'][t]['own_bank']['mean']:8.4f}" for t in DATASETS))

    if len(seeds) > 1:
        base = out["by_weight"][str(REFERENCE_W)]["benchmark"]["gap"]["per_seed"]
        tests = {str(w): paired_test(out["by_weight"][str(w)]["benchmark"]["gap"]["per_seed"],
                                     base) for w in WEIGHTS if w != REFERENCE_W}
        holm(tests)
        out["gap_vs_reference_weight"] = tests
        print(f"\n  paired t-tests: gap(w) - gap({REFERENCE_W}) (df={len(seeds) - 1}, "
              f"Holm over {len(tests)})")
        for w, r in tests.items():
            print(f"    w={w:5s} diff={r['mean_diff']:+.4f} t={r['t']:+.2f} "
                  f"p={r['p']:.4f} p_holm={r['p_holm']:.4f}")
    else:
        print("\n  one seed: paired tests skipped")

    write_json(args.out, out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
