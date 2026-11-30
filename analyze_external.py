"""External validation of the benchmark on the datasets of cfg.EXTERNAL_DATASETS.

For each external dataset E and each detector, from the cells written by
run_experiments.py --datasets <benchmark datasets> E:

  as target   AUROC on E's test split per reference bank: E's own (in-
              distribution) and each benchmark dataset's (foreign), per seed.
  as source   AUROC of E's bank on each benchmark dataset's test split.
  gap         per seed, in-distribution AUROC on E minus the mean AUROC on E
              of the foreign banks: the generalisation gap of the main matrix
              restricted to E as target. One-sample t-test of the per-seed gap
              against zero (two-sided, df = n_seeds - 1), Holm-adjusted over
              the reference-based detectors.

Reference-free detectors (clip_zs, winclip) have one seed-independent run per
target and a gap of zero by construction.

Cells below BELOW_CHANCE (the cut used for the main matrix, see
analyze_inversion.py) are listed with whether VISION is the source or target.

Usage:  python analyze_external.py
Output: results/external.json
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy import stats

import config as cfg
from analyze_significance import (REFERENCE_BASED, REFERENCE_FREE, RAW, holm,
                                  sd1, write_json)

BELOW_CHANCE = 0.485


def auroc(method: str, src: str, tgt: str, seed: int) -> float:
    import json
    path = RAW / method / f"seed{seed}" / f"{src}__{tgt}" / "result.json"
    if not path.exists():
        raise SystemExit(f"missing run {path}; run run_experiments.py with --datasets "
                         f"{' '.join(cfg.ALL_DATASETS)}")
    return float(json.loads(path.read_text())["image_auroc"])


def summary(values: list[float]) -> dict:
    return {"per_seed": values, "mean": float(np.mean(values)), "sd": sd1(values)}


def analyse(ext: str) -> dict:
    seeds = list(cfg.SEEDS)
    out = {"target": {}, "source": {}, "gap": {}, "reference_free": {}, "below_chance": []}
    for m in REFERENCE_BASED:
        tgt = {src: summary([auroc(m, src, ext, s) for s in seeds])
               for src in [ext] + cfg.DATASETS}
        src = {t: summary([auroc(m, ext, t, s) for s in seeds]) for t in cfg.DATASETS}
        foreign = np.mean([tgt[d]["per_seed"] for d in cfg.DATASETS], axis=0)
        gap = (np.array(tgt[ext]["per_seed"]) - foreign).tolist()
        res = stats.ttest_1samp(gap, 0.0)
        out["target"][m], out["source"][m] = tgt, src
        out["gap"][m] = {**summary(gap), "foreign_mean": float(foreign.mean()),
                         "t": float(res.statistic), "df": len(gap) - 1,
                         "p": float(res.pvalue)}
        cells = [(d, ext, tgt[d]["mean"]) for d in cfg.DATASETS] + \
                [(ext, d, src[d]["mean"]) for d in cfg.DATASETS]
        out["below_chance"] += [
            {"method": m, "source": s, "target": t, "auroc_mean": v,
             "involves_vision": "vision" in (s, t)}
            for s, t, v in cells if v < BELOW_CHANCE]
    holm(out["gap"])
    for m in REFERENCE_FREE:
        out["reference_free"][m] = auroc(m, "none", ext, 0)
    return out


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    payload = {"seeds": list(cfg.SEEDS), "below_chance_cut": BELOW_CHANCE,
               "datasets": {e: analyse(e) for e in cfg.EXTERNAL_DATASETS}}
    path = cfg.RESULTS_DIR / "external.json"
    write_json(path, payload)
    for e, r in payload["datasets"].items():
        print(f"{e}: gap per reference-based detector")
        for m, g in r["gap"].items():
            print(f"  {m:20s} {g['mean']:.3f} ± {g['sd']:.3f}  t={g['t']:.1f}  "
                  f"p_holm={g['p_holm']:.2g}")
        print(f"  reference-free: {r['reference_free']}")
        print(f"  cells below {BELOW_CHANCE}: {len(r['below_chance'])}, "
              f"{sum(not c['involves_vision'] for c in r['below_chance'])} without VISION")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
