"""Generalisation gap of PatchCore and DINO-PatchCore at equal absolute coreset
budgets (ablate_coreset_budget.py) against their own baselines.

For each budget arm and its baseline (patchcore for patchcore_budget_dino,
dino_patchcore_base for dino_budget_patchcore), per seed: the in-distribution
mean is the mean AUROC over the three source == target cells of the benchmark
datasets, the cross-dataset mean the mean over the six source != target cells,
and the gap their difference; each is reported per seed with mean and standard
deviation (ddof=1) over seeds. With more than one seed, each arm's gap, cross
and in-distribution means are compared with its baseline's by paired t-tests
across seeds; the two gap tests form one Holm family. The coreset sizes are
read from the stored results.

Input:  <raw>/coreset_budget/<arm>/seed<s>/<src>__<tgt>/result.json
        <raw>/patchcore/seed<s>/<src>__<tgt>/result.json
        <raw>/dino_patchcore_base/seed<s>/<src>__<tgt>/result.json
Output: results/coreset_budget.json

Usage:
    python analyze_coreset_budget.py [--raw results/raw] [--out results/coreset_budget.json]
                                     [--seeds S ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import config as cfg
from ablate_coreset_budget import ARMS
from analyze_significance import holm, paired_test, sd1, write_json


def result(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"missing result: {path}")
    return json.loads(path.read_text())


def summary(values: list[float]) -> dict:
    return {"per_seed": values, "mean": float(np.mean(values)), "sd": sd1(values)}


def matrix(root: Path, seeds: list[int]) -> tuple[dict, dict]:
    """AUROC per cell and per seed, and the per-seed in-dist / cross / gap summary."""
    d = cfg.DATASETS
    cells = {f"{s}__{t}": [result(root / f"seed{seed}" / f"{s}__{t}" / "result.json")
                           ["image_auroc"] for seed in seeds]
             for s in d for t in d}
    ind, cro = [], []
    for i in range(len(seeds)):
        ind.append(float(np.mean([cells[f"{x}__{x}"][i] for x in d])))
        cro.append(float(np.mean([cells[f"{s}__{t}"][i] for s in d for t in d if s != t])))
    gap = [a - b for a, b in zip(ind, cro)]
    return cells, {"in_distribution": summary(ind), "cross_dataset": summary(cro),
                   "gap": summary(gap)}


def coreset_sizes(root: Path, seeds: list[int]) -> dict:
    """Coreset size per source bank as stored by ablate_coreset_budget.py."""
    out = {}
    for s in cfg.DATASETS:
        sizes = {result(root / f"seed{seed}" / f"{s}__{s}" / "result.json")["coreset_size"]
                 for seed in seeds}
        out[s] = sorted(sizes)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=cfg.RESULTS_DIR / "raw")
    ap.add_argument("--out", type=Path, default=cfg.RESULTS_DIR / "coreset_budget.json")
    ap.add_argument("--seeds", nargs="+", type=int, default=cfg.SEEDS)
    args = ap.parse_args()
    seeds = args.seeds

    out = {"seeds": seeds, "datasets": cfg.DATASETS, "arms": {}, "baselines": {},
           "tests": {}}
    print(f"{'set':24s} {'in-dist':>8s} {'cross':>8s} {'gap':>8s}")
    for arm, (method, budget_of) in ARMS.items():
        cells, summ = matrix(args.raw / "coreset_budget" / arm, seeds)
        base_cells, base_summ = matrix(args.raw / method, seeds)
        base_cfg = result(args.raw / method / f"seed{seeds[0]}"
                          / f"{cfg.DATASETS[0]}__{cfg.DATASETS[0]}" / "result.json")["config"]
        out["arms"][arm] = {"method": method, "budget_of": budget_of,
                            "coreset_size_per_source": coreset_sizes(
                                args.raw / "coreset_budget" / arm, seeds),
                            **summ, "cells": {k: summary(v) for k, v in cells.items()}}
        out["baselines"][method] = {"coreset_ratio": base_cfg.get("coreset_ratio"),
                                    **base_summ,
                                    "cells": {k: summary(v) for k, v in base_cells.items()}}
        for name, s in ((arm, summ), (f"{method} (baseline)", base_summ)):
            print(f"{name:24s} {s['in_distribution']['mean']:8.4f} "
                  f"{s['cross_dataset']['mean']:8.4f} {s['gap']['mean']:8.4f}")
        if len(seeds) > 1:
            out["tests"][arm] = {
                q: paired_test(summ[q]["per_seed"], base_summ[q]["per_seed"])
                for q in ("gap", "cross_dataset", "in_distribution")}

    if len(seeds) > 1:
        # One Holm family: the two arms' gap against their own baseline.
        gap_tests = {arm: out["tests"][arm]["gap"] for arm in out["tests"]}
        holm(gap_tests)
        print(f"\n  paired t-tests, arm minus own baseline (df={len(seeds) - 1}; "
              f"Holm over the {len(gap_tests)} gap tests)")
        for arm, tests in out["tests"].items():
            for q, r in tests.items():
                extra = f" p_holm={r['p_holm']:.4f}" if "p_holm" in r else ""
                print(f"    {arm:24s} {q:16s} diff={r['mean_diff']:+.4f} t={r['t']:+.2f} "
                      f"p={r['p']:.4f}{extra}")
    else:
        print("\n  one seed: paired tests skipped")

    write_json(args.out, out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
