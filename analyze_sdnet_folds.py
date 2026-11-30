"""Summary of the five-fold check of the SDNET2018 test sample.

Reads the cells of run_sdnet_folds.py and reports, per detector and cell,

  per_fold        AUROC of each photograph fold (fold 4 is the main run's split)
  across_folds    mean, sd, min and max over the folds: the spread that the
                  choice of the tested fifth of the photographs produces
  pooled          for the foreign banks (mvtec->sdnet, vision->sdnet), whose
                  scores are comparable across folds, the AUROC over all
                  photographs scored once each, with a photograph-cluster
                  bootstrap interval; the SDNET bank changes with the fold, so
                  its cells are not pooled
  main_run        the benchmark cell (results/raw, seed 0) and, for fold 4, the
                  largest score difference to the fold cell (determinism check)
  patch_split     the value under a patch-level split (preprocess.py
                  --sdnet-split patch), if its result set is given (--patch-split DIR)

Output: results/sdnet_folds.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

import config as cfg
from analyze_significance import auroc, sd1, write_json
from run_sdnet_folds import FOLD_METHODS, FOREIGN, N_FOLDS

CELLS = ["sdnet__sdnet", "mvtec__sdnet", "vision__sdnet", "sdnet__mvtec", "sdnet__vision"]
_PHOTO = re.compile(r"/(C[WDP]|U[WDP])/(\d+)-")


def photograph(path: str) -> str:
    m = _PHOTO.search(path)
    return f"{m.group(1)[1]}/{m.group(2)}" if m else path


def load(d: Path):
    z = np.load(d / "scores.npz", allow_pickle=False)
    return (z["scores"].astype(float), z["labels"].astype(int),
            np.array([str(p) for p in z["paths"]]))


def cluster_bootstrap(scores, labels, paths, n_boot: int, seed: int = 0) -> list[float]:
    ph = np.array([photograph(p) for p in paths])
    ids, inv = np.unique(ph, return_inverse=True)
    members = [np.where(inv == i)[0] for i in range(len(ids))]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        sel = np.concatenate([members[i] for i in pick])
        out.append(auroc(scores[sel], labels[sel]))
    q = np.percentile(out, [2.5, 97.5])
    return [float(q[0]), float(q[1])]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=cfg.RESULTS_DIR / "raw" / "sdnet_folds")
    ap.add_argument("--main-raw", type=Path, default=cfg.RESULTS_DIR / "raw")
    ap.add_argument("--patch-split", type=Path, default=None,
                    help="raw/ directory of results under the patch-level split "
                         "(preprocess.py --sdnet-split patch)")
    ap.add_argument("--methods", nargs="+", default=FOLD_METHODS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--output", type=Path, default=cfg.RESULTS_DIR / "sdnet_folds.json")
    a = ap.parse_args()

    folds, missing = {}, []
    for k in range(N_FOLDS):
        st = cfg.SDNET_FOLDS_ROOT / f"fold{k}" / "stats.json"
        if st.exists():
            s = json.loads(st.read_text())
            folds[k] = {"test_photographs": sum(v["test_photographs"] for v in s["photographs"].values()),
                        "test_normal": s["test_normal"], "test_cracked": s["test_cracked"],
                        "reference": s["train_normal"]}

    cells = {}
    for m in a.methods:
        cells[m] = {}
        for cell in CELLS:
            per_fold, data = {}, {}
            for k in range(N_FOLDS):
                d = a.raw / f"fold{k}" / m / f"seed{a.seed}" / cell
                if not (d / "scores.npz").exists():
                    missing.append(str(d))
                    continue
                data[k] = load(d)
                per_fold[k] = auroc(data[k][0], data[k][1])
            if not per_fold:
                continue
            vals = list(per_fold.values())
            entry = {
                "per_fold": {str(k): v for k, v in per_fold.items()},
                "across_folds": {"mean": float(np.mean(vals)), "sd": sd1(vals),
                                 "min": float(min(vals)), "max": float(max(vals)),
                                 "n_folds": len(vals)},
            }
            src, tgt = cell.split("__")
            if src in FOREIGN and len(data) == N_FOLDS:
                sc = np.concatenate([data[k][0] for k in sorted(data)])
                lb = np.concatenate([data[k][1] for k in sorted(data)])
                pt = np.concatenate([data[k][2] for k in sorted(data)])
                assert len(set(pt)) == len(pt), f"{m} {cell}: a patch in two folds"
                entry["pooled"] = {"auroc": auroc(sc, lb), "n_test": int(len(lb)),
                                   "n_photographs": len({photograph(p) for p in pt}),
                                   "ci95_photo_bootstrap": cluster_bootstrap(sc, lb, pt, a.boot)}
            main_dir = a.main_raw / m / f"seed{a.seed}" / cell
            if (main_dir / "scores.npz").exists():
                ms, ml, mp = load(main_dir)
                entry["main_run"] = {"auroc": auroc(ms, ml)}
                if N_FOLDS - 1 in data:
                    # Same images, possibly in another order and under another
                    # root (data/sdnet2018_folds/fold4 vs data/sdnet2018).
                    fs, fl, fp = data[N_FOLDS - 1]
                    # SDNET paths: <subset>/<class dir>/<patch>; foreign targets
                    # share the root with the main run, so the full path is the key.
                    key = (lambda p: "/".join(Path(p).parts[-3:])) if tgt == "sdnet" else str
                    fold_scores = {key(p): s for p, s in zip(fp, fs)}
                    if set(fold_scores) == {key(p) for p in mp}:
                        diff = max(abs(float(s) - fold_scores[key(p)]) for p, s in zip(mp, ms))
                        entry["main_run"]["max_abs_score_diff_fold4"] = diff
                    else:
                        entry["main_run"]["max_abs_score_diff_fold4"] = "different test images"
            if a.patch_split is not None:
                r = a.patch_split / m / f"seed{a.seed}" / cell / "result.json"
                if r.exists():
                    entry["patch_split"] = {"auroc": json.loads(r.read_text())["image_auroc"]}
            cells[m][cell] = entry

    payload = {"description": __doc__.split("Output:")[0].strip(),
               "seed": a.seed, "n_folds": N_FOLDS, "folds": folds,
               "cells": cells, "missing_cells": missing}
    write_json(a.output, payload)
    print(f"wrote {a.output}")
    print(f"{'method':22s}{'cell':16s}{'folds (mean ± sd [min, max])':34s}{'pooled [CI]':26s}"
          f"{'main':>7s}{'patch':>7s}")
    for m, d in cells.items():
        for cell, e in d.items():
            x = e["across_folds"]
            sd = f"{x['sd']:.3f}" if x["sd"] is not None else "  -  "
            row = f"{m:22s}{cell:16s}{x['mean']:.3f} ± {sd} [{x['min']:.3f}, {x['max']:.3f}]      "
            if "pooled" in e:
                c = e["pooled"]["ci95_photo_bootstrap"]
                row += f"{e['pooled']['auroc']:.3f} [{c[0]:.3f}, {c[1]:.3f}]    "
            else:
                row += " " * 26
            row += f"{e.get('main_run', {}).get('auroc', float('nan')):7.3f}"
            row += f"{e.get('patch_split', {}).get('auroc', float('nan')):7.3f}"
            print(row)
    for m, d in cells.items():
        for cell, e in d.items():
            diff = e.get("main_run", {}).get("max_abs_score_diff_fold4")
            if diff is not None:
                print(f"  fold 4 vs main run, {m} {cell}: max |score diff| = {diff}")
    if missing:
        print(f"  missing cells: {len(missing)}")


if __name__ == "__main__":
    main()
