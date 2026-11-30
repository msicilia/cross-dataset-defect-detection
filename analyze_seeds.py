"""Are five seeds enough? Precision, sensitivity and stability of the seed-based results.

Part A uses the five seeds of the paper (cfg.SEEDS):

  precision    95% half-width of a five-seed mean, t_{0.975,4} * sd / sqrt(5),
               over the 45 reference-based cells of the main matrix and the
               five generalisation gaps.
  sensitivity  smallest true difference each paired test of the paper detects
               with 80% power at alpha = 0.05 (two-sided, noncentral t, df=4),
               given the observed SD of its per-seed differences; also at the
               Bonferroni level alpha / family size, a bound on Holm's.
  stability    every paired-test family of analyze_significance.py recomputed
               on each four-seed subset (leave one seed out), with Holm within
               the family: how many significance decisions (p_holm < 0.05)
               differ from the five-seed decision.

Part B adds the five further seeds of cfg.EXTRA_SEEDS, run for the detectors of
cfg.EXTRA_SEED_METHODS (run_experiments.py --seeds ...):

  for each cell and gap, the ten-seed mean against the five-seed mean;
  the paired gap tests among those detectors (Holm within them) with five and
  with ten seeds, and whether each decision agrees.

Usage:  python analyze_seeds.py [--five-only]
Output: results/seeds.json
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations

import numpy as np
from scipy import optimize, stats

import config as cfg
from analyze_significance import (BACKBONES, RAW, REFERENCE_BASED, holm, paired_test,
                                  sd1, write_json)

ALPHA = 0.05
POWER = 0.8
VISION_FREE = ["sdnet", "mvtec"]


def auroc(method: str, src: str, tgt: str, seed: int) -> float:
    path = RAW / method / f"seed{seed}" / f"{src}__{tgt}" / "result.json"
    if not path.exists():
        raise SystemExit(f"missing run {path}")
    return float(json.loads(path.read_text())["image_auroc"])


def per_seed(method: str, seeds: list[int], datasets: list[str]) -> dict:
    """Per-seed in-distribution mean, cross-dataset mean and gap over `datasets`."""
    ind, cro = [], []
    for s in seeds:
        ind.append(np.mean([auroc(method, d, d, s) for d in datasets]))
        cro.append(np.mean([auroc(method, a, b, s) for a in datasets for b in datasets if a != b]))
    ind, cro = np.array(ind), np.array(cro)
    return {"in_dist": ind, "cross": cro, "gap": ind - cro}


def half_width(values) -> float:
    n = len(values)
    return float(stats.t.ppf(0.975, n - 1) * np.std(values, ddof=1) / np.sqrt(n))


def detectable(sd_diff: float, n: int, alpha: float) -> float:
    """Smallest true mean difference a paired t-test detects with POWER."""
    df = n - 1
    crit = stats.t.ppf(1 - alpha / 2, df)

    def power(delta):
        ncp = delta / (sd_diff / np.sqrt(n))
        # The lower tail is negligible for positive ncp and scipy returns NaN
        # for it at large ncp, so it counts as zero there.
        lower = np.nan_to_num(stats.nct.cdf(-crit, df, ncp))
        return stats.nct.sf(crit, df, ncp) + lower - POWER

    # Noncentrality 50 is far beyond what 80% power needs at any alpha used here.
    return float(optimize.brentq(power, 1e-12, 50 * sd_diff / np.sqrt(n)))


def families(seeds: list[int], detectors: list[str]) -> dict:
    """The paired-test families of analyze_significance.py on the given seeds."""
    full = {m: per_seed(m, seeds, cfg.DATASETS) for m in detectors}
    vf = {m: per_seed(m, seeds, VISION_FREE) for m in detectors}
    out = {"paradigm_full": {f"{a}-{b}": paired_test(full[a]["gap"], full[b]["gap"])
                             for a, b in combinations(detectors, 2)},
           "paradigm_vision_free": {f"{a}-{b}": paired_test(vf[a]["gap"], vf[b]["gap"])
                                    for a, b in combinations(detectors, 2)}}
    if set(BACKBONES) <= set(detectors) or detectors == REFERENCE_BASED:
        bb = {m: per_seed(m, seeds, cfg.DATASETS) for m in BACKBONES}
        out["backbone_cross"] = {f"{a}-{b}": paired_test(bb[a]["cross"], bb[b]["cross"])
                                 for a, b in combinations(BACKBONES, 2)}
        out["backbone_in_dist"] = {f"{a}-{b}": paired_test(bb[a]["in_dist"], bb[b]["in_dist"])
                                   for a, b in combinations(BACKBONES, 2)}
    for fam in out.values():
        holm(fam)
    return out


def significant(test: dict) -> bool:
    return test["p_holm"] < ALPHA


def part_a() -> dict:
    seeds = list(cfg.SEEDS)
    n = len(seeds)
    cells = [np.array([auroc(m, s, t, seed) for seed in seeds])
             for m in REFERENCE_BASED for s in cfg.DATASETS for t in cfg.DATASETS]
    hw_cells = [half_width(v) for v in cells]
    gaps = {m: per_seed(m, seeds, cfg.DATASETS)["gap"] for m in REFERENCE_BASED}
    precision = {"cell_half_width": {"mean": float(np.mean(hw_cells)),
                                     "median": float(np.median(hw_cells)),
                                     "max": float(np.max(hw_cells)), "n_cells": len(cells)},
                 "gap_half_width": {m: half_width(g) for m, g in gaps.items()}}

    five = families(seeds, REFERENCE_BASED)
    sensitivity = {}
    for fam, tests in five.items():
        m = len(tests)
        sensitivity[fam] = {}
        for k, r in tests.items():
            sd_diff = abs(r["mean_diff"]) * np.sqrt(r["n"]) / abs(r["t"]) if r["t"] else None
            sensitivity[fam][k] = {
                "observed_diff": r["mean_diff"], "sd_diff": sd_diff,
                "detectable_alpha": detectable(sd_diff, n, ALPHA) if sd_diff else None,
                "detectable_bonferroni": detectable(sd_diff, n, ALPHA / m) if sd_diff else None,
                "significant": significant(r)}

    flips = {fam: {"tests": len(tests), "subsets": n, "decisions_changed": 0, "changed": []}
             for fam, tests in five.items()}
    for drop in seeds:
        sub = [s for s in seeds if s != drop]
        four = families(sub, REFERENCE_BASED)
        for fam, tests in four.items():
            for k, r in tests.items():
                if significant(r) != significant(five[fam][k]):
                    flips[fam]["decisions_changed"] += 1
                    flips[fam]["changed"].append({"test": k, "dropped_seed": drop,
                                                  "p_holm_4": r["p_holm"],
                                                  "p_holm_5": five[fam][k]["p_holm"]})
    return {"seeds": seeds, "precision": precision, "sensitivity": sensitivity,
            "leave_one_out": flips}


def part_b() -> dict:
    five, ten = list(cfg.SEEDS), list(cfg.SEEDS) + list(cfg.EXTRA_SEEDS)
    methods = list(cfg.EXTRA_SEED_METHODS)
    cells, gaps = {}, {}
    for m in methods:
        for s in cfg.DATASETS:
            for t in cfg.DATASETS:
                v = np.array([auroc(m, s, t, seed) for seed in ten])
                cells[f"{m}/{s}__{t}"] = {"mean_5": float(v[:5].mean()), "mean_10": float(v.mean()),
                                         "sd_5": sd1(v[:5]), "sd_10": sd1(v),
                                         "half_width_10": half_width(v)}
        g = per_seed(m, ten, cfg.DATASETS)["gap"]
        gaps[m] = {"mean_5": float(g[:5].mean()), "mean_10": float(g.mean()),
                   "sd_5": sd1(g[:5]), "sd_10": sd1(g), "half_width_10": half_width(g),
                   "five_seed_mean_inside_ten_seed_ci":
                       bool(abs(g[:5].mean() - g.mean()) <= half_width(g))}
    shift = [abs(c["mean_10"] - c["mean_5"]) for c in cells.values()]
    tests = {}
    for label, seeds in (("five", five), ("ten", ten)):
        fam = families(seeds, methods)["paradigm_full"]
        tests[label] = fam
    agree = {k: significant(tests["five"][k]) == significant(tests["ten"][k])
             for k in tests["five"]}
    return {"methods": methods, "seeds": ten, "cells": cells, "gaps": gaps,
            "cell_mean_shift": {"mean": float(np.mean(shift)), "max": float(np.max(shift))},
            "paradigm_full": tests, "decisions_agree": agree,
            "all_decisions_agree": all(agree.values())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--five-only", action="store_true", help="skip part B")
    args = ap.parse_args()
    payload = {"alpha": ALPHA, "power": POWER, "five_seeds": part_a()}
    if not args.five_only:
        payload["ten_seeds"] = part_b()
    path = cfg.RESULTS_DIR / "seeds.json"
    write_json(path, payload)

    a = payload["five_seeds"]
    p = a["precision"]
    print(f"cell 95% half-width (5 seeds): mean {p['cell_half_width']['mean']:.4f}, "
          f"median {p['cell_half_width']['median']:.4f}, max {p['cell_half_width']['max']:.4f}")
    print("gap half-widths:", {m: round(v, 4) for m, v in p["gap_half_width"].items()})
    for fam, tests in a["sensitivity"].items():
        d = [t["detectable_alpha"] for t in tests.values() if t["detectable_alpha"]]
        print(f"{fam:22s} detectable diff at 80% power: median {np.median(d):.4f}, "
              f"max {np.max(d):.4f}; leave-one-out decision changes "
              f"{a['leave_one_out'][fam]['decisions_changed']}"
              f"/{a['leave_one_out'][fam]['tests'] * a['leave_one_out'][fam]['subsets']}")
    if "ten_seeds" in payload:
        b = payload["ten_seeds"]
        print(f"10 vs 5 seeds: cell mean shift mean {b['cell_mean_shift']['mean']:.4f}, "
              f"max {b['cell_mean_shift']['max']:.4f}; all paired decisions agree: "
              f"{b['all_decisions_agree']}")
        for m, g in b["gaps"].items():
            print(f"  {m:20s} gap 5: {g['mean_5']:.4f}  10: {g['mean_10']:.4f} "
                  f"(±{g['half_width_10']:.4f})")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
