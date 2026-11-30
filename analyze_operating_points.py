"""Operating points of the benchmark: precision-recall, and sensitivity at a
fixed false-positive rate with and without target labels.

AUROC ranks the test images of a target but does not say what sensitivity an
inspection system reaches at a tolerable false-alarm rate, nor how to pick the
threshold when the target has no defect labels. For every cell (method, source
bank, target) over cfg.ALL_DATASETS, per seed and then as mean and SD (ddof=1)
over seeds:

  ap                   average precision of the defective class (area under
                       the precision-recall curve, sklearn
                       average_precision_score). Its chance level is the
                       prevalence, the fraction of defective test images,
                       reported alongside.
  tpr_at_fpr05 / 01    oracle operating points: the largest true-positive rate
                       among the thresholds whose false-positive rate on the
                       target is at most 5% (1%), read off the target's own
                       ROC curve (sklearn roc_curve, no thresholds dropped).
                       These use the target's labels and bound what any
                       threshold rule can reach.
  transferred          label-free operating points. The threshold is the 95th
                       (99th) percentile of the detector's scores on the
                       NORMAL TEST IMAGES OF THE SOURCE dataset (cell
                       <src>__<src> of the same method and seed, labels == 0):
                       the score below which 95% (99%) of the source's own
                       defect-free images fall. It is applied unchanged to the
                       target, an image being flagged when its score exceeds
                       the threshold, and the false-positive and true-positive
                       rates achieved on the target are reported as
                       fpr_transferred and tpr_transferred. No target label,
                       defective or normal, enters the choice. On the diagonal
                       (src == tgt) the threshold is set on the images it is
                       evaluated on, so fpr_transferred is the nominal rate by
                       construction (threshold_in_sample).

Reference-free detectors (clip_zs, winclip) have one seed-0 run per target and
no source. Their label-free threshold is a target-independent prior: the same
percentiles of the detector's scores on the normal test images of each OTHER
dataset, reported per prior dataset under transferred_prior.

For each target, the cell with the highest mean tpr_at_fpr05 and the one with
the highest mean tpr_transferred at the 95th percentile are listed, overall
and restricted to cross-dataset banks (src != tgt; reference-free detectors
count as cross-dataset).

Missing or single-class cells are skipped and listed under `missing`.

Usage:  python analyze_operating_points.py [--raw results/raw]
                                           [--output results/operating_points.json]
Output: results/operating_points.json
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

import config as cfg
from analyze_significance import (REFERENCE_BASED, REFERENCE_FREE, sd1, seeds_for,
                                  write_json)

FPR_TARGETS = {"tpr_at_fpr05": 0.05, "tpr_at_fpr01": 0.01}
PERCENTILES = {"p95": 95.0, "p99": 99.0}
# A transferred 95th-percentile threshold "holds" when the FPR it achieves on
# the target does not exceed the nominal rate it was set for.
FPR_HELD = 0.05
METHODS = REFERENCE_BASED + REFERENCE_FREE

DESCRIPTION = {
    "cells": "cells[method][src__tgt][metric] = {per_seed, seeds, mean, sd}; sd has "
             "ddof=1 and is null with one seed. src is 'none' for reference-free "
             "detectors, which have a single seed-0 run per target.",
    "n_test": "number of target test images; n_defective of them carry label 1.",
    "prevalence": "fraction of defective target test images: the chance level of ap.",
    "ap": "average precision of the defective class (sklearn average_precision_score).",
    "auroc": "image-level AUROC (sklearn roc_auc_score), as a cross-check with "
             "significance.json / external.json.",
    "tpr_at_fpr05": "oracle: largest TPR among thresholds with FPR <= 0.05 on the "
                    "target's own ROC curve (uses target labels).",
    "tpr_at_fpr01": "oracle: largest TPR among thresholds with FPR <= 0.01 on the "
                    "target's own ROC curve (uses target labels).",
    "threshold_p95": "label-free threshold: 95th percentile of the detector's scores on "
                     "the normal test images of the source dataset (cell "
                     "<src>__<src>, same method and seed, labels == 0). These images "
                     "carry no defect label of the target; no target image is used.",
    "threshold_p99": "as threshold_p95 with the 99th percentile.",
    "fpr_transferred_p95": "fraction of normal target images whose score exceeds "
                           "threshold_p95 (achieved false-positive rate on the target).",
    "tpr_transferred_p95": "fraction of defective target images whose score exceeds "
                           "threshold_p95 (achieved sensitivity on the target).",
    "fpr_transferred_p99": "as fpr_transferred_p95 with threshold_p99.",
    "tpr_transferred_p99": "as tpr_transferred_p95 with threshold_p99.",
    "threshold_source": "where the label-free threshold comes from, in words.",
    "threshold_in_sample": "true on diagonal cells (src == tgt), where the threshold is "
                           "set on the very images it is evaluated on.",
    "transferred_prior": "reference-free detectors only: transferred_prior[D] holds the "
                         "threshold_*, fpr_transferred_* and tpr_transferred_* metrics "
                         "with the threshold taken from the detector's scores on the "
                         "normal test images of dataset D != target (a "
                         "target-independent prior, no source bank exists).",
    "best_by_target": "per target, the cell with the highest mean tpr_at_fpr05 and the "
                      "one with the highest mean tpr_transferred_p95 (its achieved "
                      "fpr_transferred_p95 alongside), overall and among cross-dataset "
                      "banks (src != tgt; reference-free detectors included, one "
                      "candidate per prior dataset). A transferred threshold that "
                      "flags every image reaches tpr 1 at fpr 1, so the *_fpr_held "
                      "entries repeat the choice among the cells whose mean "
                      "fpr_transferred_p95 <= 0.05, the rate the threshold was set for; "
                      "null when no cell holds it.",
    "missing": "cells, seeds or threshold sources that were not found and were skipped.",
    "flag_rule": "an image is flagged defective when score > threshold.",
}


def sources_for(method: str) -> list[str]:
    return ["none"] if method in REFERENCE_FREE else list(cfg.ALL_DATASETS)


def npz_path(raw: Path, method: str, src: str, tgt: str, seed: int) -> Path:
    return raw / method / f"seed{seed}" / f"{src}__{tgt}" / "scores.npz"


def load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(path, allow_pickle=False)
    return z["scores"].astype(np.float64), z["labels"].astype(np.int64)


def tpr_at_fpr(scores: np.ndarray, labels: np.ndarray, max_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    return float(tpr[fpr <= max_fpr].max())


def oracle_metrics(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    out = {"prevalence": float(labels.mean()),
           "ap": float(average_precision_score(labels, scores)),
           "auroc": float(roc_auc_score(labels, scores))}
    for name, max_fpr in FPR_TARGETS.items():
        out[name] = tpr_at_fpr(scores, labels, max_fpr)
    return out


def normal_thresholds(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Score percentiles over the normal (label 0) images of a cell."""
    normal = scores[labels == 0]
    return {k: float(np.percentile(normal, q)) for k, q in PERCENTILES.items()}


def transferred_metrics(scores: np.ndarray, labels: np.ndarray,
                        thresholds: dict[str, float]) -> dict[str, float]:
    """FPR and TPR on the target of fixed thresholds set elsewhere."""
    out = {}
    for k, thr in thresholds.items():
        flagged = scores > thr
        out[f"threshold_{k}"] = thr
        out[f"fpr_transferred_{k}"] = float(flagged[labels == 0].mean())
        out[f"tpr_transferred_{k}"] = float(flagged[labels == 1].mean())
    return out


def summarise(per_seed: dict[int, dict[str, float]]) -> dict[str, dict]:
    """{seed: {metric: value}} -> {metric: {per_seed, seeds, mean, sd}}."""
    seeds = sorted(per_seed)
    out = {}
    for metric in per_seed[seeds[0]]:
        vals = [per_seed[s][metric] for s in seeds]
        out[metric] = {"per_seed": vals, "seeds": seeds,
                       "mean": float(np.mean(vals)), "sd": sd1(vals)}
    return out


def analyse_cell(raw: Path, method: str, src: str, tgt: str,
                 missing: list[str]) -> dict | None:
    reference_free = method in REFERENCE_FREE
    priors = [d for d in cfg.ALL_DATASETS if d != tgt] if reference_free else []
    oracle: dict[int, dict] = {}
    transferred: dict[int, dict] = {}
    by_prior: dict[str, dict[int, dict]] = {d: {} for d in priors}
    n_test = n_defective = None

    for seed in seeds_for(method):
        path = npz_path(raw, method, src, tgt, seed)
        if not path.exists():
            missing.append(f"{method}/seed{seed}/{src}__{tgt}: no scores.npz")
            continue
        scores, labels = load(path)
        if labels.min() == labels.max():
            missing.append(f"{method}/seed{seed}/{src}__{tgt}: single class in labels")
            continue
        n_test, n_defective = int(len(labels)), int(labels.sum())
        oracle[seed] = oracle_metrics(scores, labels)
        # Label-free thresholds: source normals, or each other dataset's normals.
        for d in (priors if reference_free else [src]):
            p = npz_path(raw, method, src, d, seed)
            if not p.exists():
                missing.append(f"{method}/seed{seed}/{src}__{tgt}: threshold source "
                               f"{src}__{d} missing")
                continue
            m = transferred_metrics(scores, labels, normal_thresholds(*load(p)))
            (by_prior[d] if reference_free else transferred)[seed] = m

    if not oracle:
        return None
    cell = {"method": method, "source": src, "target": tgt,
            "n_test": n_test, "n_defective": n_defective, **summarise(oracle)}
    if reference_free:
        cell["threshold_source"] = ("normal test images of each other dataset "
                                    "(target-independent prior; see transferred_prior)")
        cell["transferred_prior"] = {d: summarise(v) for d, v in by_prior.items() if v}
    else:
        cell["threshold_source"] = (f"normal test images of {src} (cell "
                                    f"{method}/{src}__{src}, same seed)")
        cell["threshold_in_sample"] = src == tgt
        if transferred:
            cell.update(summarise(transferred))
    return cell


def best(entries: list[dict], key: str) -> dict | None:
    return max(entries, key=lambda e: e[key]) if entries else None


def best_by_target(cells: dict) -> dict:
    out = {}
    for tgt in cfg.ALL_DATASETS:
        oracle, transferred = [], []
        for method, by_key in cells.items():
            for c in by_key.values():
                if c["target"] != tgt:
                    continue
                base = {"method": method, "source": c["source"],
                        "cross_dataset": c["source"] != tgt}
                oracle.append({**base, "tpr_at_fpr05": c["tpr_at_fpr05"]["mean"],
                               "sd": c["tpr_at_fpr05"]["sd"]})
                found = {None: c} if "tpr_transferred_p95" in c else {}
                found.update(c.get("transferred_prior", {}))
                for prior, m in found.items():
                    transferred.append({
                        **base, "prior": prior,
                        "tpr_transferred_p95": m["tpr_transferred_p95"]["mean"],
                        "sd": m["tpr_transferred_p95"]["sd"],
                        "fpr_transferred_p95": m["fpr_transferred_p95"]["mean"]})
        cross = [e for e in oracle if e["cross_dataset"]]
        cross_t = [e for e in transferred if e["cross_dataset"]]
        held = [e for e in transferred if e["fpr_transferred_p95"] <= FPR_HELD]
        cross_held = [e for e in held if e["cross_dataset"]]
        out[tgt] = {
            "tpr_at_fpr05": {"overall": best(oracle, "tpr_at_fpr05"),
                             "cross_dataset": best(cross, "tpr_at_fpr05")},
            "tpr_transferred_p95": {"overall": best(transferred, "tpr_transferred_p95"),
                                    "cross_dataset": best(cross_t, "tpr_transferred_p95"),
                                    "overall_fpr_held": best(held, "tpr_transferred_p95"),
                                    "cross_dataset_fpr_held": best(cross_held,
                                                                   "tpr_transferred_p95")},
        }
    return out


def fmt(cell: dict, metric: str) -> str:
    return f"{cell[metric]['mean']:6.3f}" if metric in cell else f"{'-':>6s}"


def print_cell(key: str, c: dict) -> None:
    line = (f"  {key:36s} {fmt(c, 'ap')} {fmt(c, 'prevalence')} {fmt(c, 'tpr_at_fpr05')} "
            f"{fmt(c, 'tpr_at_fpr01')}")
    if "transferred_prior" in c:
        for d, m in c["transferred_prior"].items():
            print(f"{line} {fmt(m, 'fpr_transferred_p95')} {fmt(m, 'tpr_transferred_p95')} "
                  f"{fmt(m, 'fpr_transferred_p99')} {fmt(m, 'tpr_transferred_p99')}  "
                  f"prior={d}")
            line = " " * len(line)
    else:
        print(f"{line} {fmt(c, 'fpr_transferred_p95')} {fmt(c, 'tpr_transferred_p95')} "
              f"{fmt(c, 'fpr_transferred_p99')} {fmt(c, 'tpr_transferred_p99')}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=cfg.RESULTS_DIR / "raw")
    ap.add_argument("--output", type=Path, default=cfg.RESULTS_DIR / "operating_points.json")
    args = ap.parse_args()

    cells: dict[str, dict] = {}
    missing: list[str] = []
    print(f"  {'cell':36s} {'AP':>6s} {'prev':>6s} {'tpr@5':>6s} {'tpr@1':>6s} "
          f"{'fpr95':>6s} {'tpr95':>6s} {'fpr99':>6s} {'tpr99':>6s}")
    for method in METHODS:
        for src in sources_for(method):
            for tgt in cfg.ALL_DATASETS:
                cell = analyse_cell(args.raw, method, src, tgt, missing)
                if cell is None:
                    continue
                cells.setdefault(method, {})[f"{src}__{tgt}"] = cell
                print_cell(f"{method}/{src}__{tgt}", cell)

    summary = best_by_target(cells)
    print("\n  best per target (mean over seeds)")
    for tgt, s in summary.items():
        for metric in ("tpr_at_fpr05", "tpr_transferred_p95"):
            for scope, e in s[metric].items():
                if e is None:
                    print(f"    {tgt:7s} {metric:20s} {scope:22s} none")
                    continue
                prior = f" prior={e['prior']}" if e.get("prior") else ""
                extra = (f" (fpr {e['fpr_transferred_p95']:.3f})"
                         if metric == "tpr_transferred_p95" else "")
                print(f"    {tgt:7s} {metric:20s} {scope:22s} "
                      f"{e['method']}/{e['source']}{prior} = {e[metric]:.3f}{extra}")
    if missing:
        print(f"\n  skipped {len(missing)} missing items (see 'missing' in the JSON)")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {
        "description": DESCRIPTION,
        "config": {"raw": str(args.raw), "seeds": list(cfg.SEEDS), "methods": METHODS,
                   "reference_based": REFERENCE_BASED, "reference_free": REFERENCE_FREE,
                   "datasets": list(cfg.ALL_DATASETS), "fpr_targets": FPR_TARGETS,
                   "percentiles": PERCENTILES, "flag_rule": DESCRIPTION["flag_rule"]},
        "cells": cells, "best_by_target": summary, "missing": missing,
    })
    print(f"\n  written to {args.output}")


if __name__ == "__main__":
    main()
