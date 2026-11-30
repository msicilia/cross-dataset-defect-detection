"""Five-fold check of the SDNET2018 test sample.

The photograph split of preprocess_sdnet tests one fifth of the photographs
(47 of 230). Which fifth is drawn moves the AUROC of every SDNET2018 cell by a
few hundredths. This script scores each of the five photograph folds in turn,
so that every photograph is tested once with a reference set that never shares
a photograph with it. Fold 4 is the test split of the main run, so its cells
double as a determinism check against results/raw.

Cells per fold and detector: sdnet->sdnet, sdnet->mvtec, sdnet->vision with the
fold's reference set as bank, and mvtec->sdnet, vision->sdnet with the
benchmark banks. The foreign banks do not depend on the fold and are built
once; the SDNET bank is rebuilt per fold. Scores, labels and paths are stored
as in the benchmark, so analyze_sdnet_folds.py can pool the folds.

Results: results/raw/sdnet_folds/fold<k>/<method>/seed<s>/<source>__<target>/

Usage:  python run_sdnet_folds.py [--folds K ...] [--methods M ...]
                                  [--seeds S ...] [--device D] [--results-root DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import config as cfg
from common import build_dataset, cell_done, pick_device, save_cell
from evaluate import image_level_metrics
from preprocess import preprocess_sdnet_folds
from run_experiments import METHODS, REFERENCE_FREE, build_method, method_params

N_FOLDS = 5
FOLD_METHODS = ["patchcore", "dino_patchcore_base", "spade", "padim"]
FOREIGN = ["mvtec", "vision"]


def cell_config(method: str, fold: int, source: str, target: str, seed: int) -> dict:
    return {"experiment": "sdnet_folds", "fold": fold, "n_folds": N_FOLDS,
            "method": method, "source": source, "target": target, "seed": seed,
            **method_params(method)}


def fold_root(k: int) -> Path:
    return cfg.SDNET_FOLDS_ROOT / f"fold{k}"


def ensure_folds() -> None:
    if all((fold_root(k) / "manifest_test.json").exists() for k in range(N_FOLDS)):
        return
    if not preprocess_sdnet_folds(cfg.DATASET_PATHS["sdnet"], cfg.SDNET_FOLDS_ROOT, N_FOLDS):
        raise SystemExit("SDNET2018 not found; see setup_data.sh")


def run(folds: list[int], methods: list[str], seeds: list[int], device: str,
        raw: Path) -> None:
    ensure_folds()
    main_sdnet = cfg.DATASET_PATHS["sdnet"]
    tests = {}

    def sdnet_test(k):
        if ("sdnet", k) not in tests:
            cfg.DATASET_PATHS["sdnet"] = fold_root(k)
            tests[("sdnet", k)] = build_dataset("sdnet").test()
            cfg.DATASET_PATHS["sdnet"] = main_sdnet
        return tests[("sdnet", k)]

    def foreign_test(name):
        if name not in tests:
            tests[name] = build_dataset(name).test()
        return tests[name]

    def score(model, test, out_dir, config, label):
        labels = np.array(test.labels)
        scores = model.score(test.image_paths)
        metrics = image_level_metrics(scores, labels)
        save_cell(out_dir, config,
                  {"image_auroc": metrics.image_auroc, "image_ap": metrics.image_ap},
                  device, scores=scores, labels=labels, paths=test.image_paths)
        print(f"    {label}: AUROC={metrics.image_auroc:.4f}  AP={metrics.image_ap:.4f}")

    for method in methods:
        if method in REFERENCE_FREE:
            print(f"\n=== {method}: reference-free, no SDNET bank; skipped ===")
            continue
        print(f"\n=== {method} ===")
        for seed in seeds:
            # Foreign banks: built once, scored on every fold's SDNET test split.
            for src in FOREIGN:
                pending = []
                for k in folds:
                    out_dir = raw / f"fold{k}" / method / f"seed{seed}" / f"{src}__sdnet"
                    config = cell_config(method, k, src, "sdnet", seed)
                    if not cell_done(out_dir, config):
                        pending.append((k, out_dir, config))
                if not pending:
                    print(f"  [{src}, seed {seed}] all folds done")
                    continue
                model = build_method(method, device)
                print(f"  fitting on {src} (seed {seed})")
                model.fit(build_dataset(src).normal_train().image_paths, seed=seed)
                for k, out_dir, config in pending:
                    score(model, sdnet_test(k), out_dir, config, f"fold {k} {src} -> sdnet")
            # SDNET bank of each fold, scored on its own test split and the foreign ones.
            for k in folds:
                pending = []
                for tgt in ["sdnet"] + FOREIGN:
                    out_dir = raw / f"fold{k}" / method / f"seed{seed}" / f"sdnet__{tgt}"
                    config = cell_config(method, k, "sdnet", tgt, seed)
                    if not cell_done(out_dir, config):
                        pending.append((tgt, out_dir, config))
                if not pending:
                    print(f"  [sdnet fold {k}, seed {seed}] all targets done")
                    continue
                model = build_method(method, device)
                cfg.DATASET_PATHS["sdnet"] = fold_root(k)
                try:
                    references = build_dataset("sdnet").normal_train().image_paths
                finally:
                    cfg.DATASET_PATHS["sdnet"] = main_sdnet
                print(f"  fitting on sdnet fold {k} ({len(references)} references, seed {seed})")
                model.fit(references, seed=seed)
                for tgt, out_dir, config in pending:
                    test = sdnet_test(k) if tgt == "sdnet" else foreign_test(tgt)
                    score(model, test, out_dir, config, f"fold {k} sdnet -> {tgt}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--folds", nargs="+", type=int, default=list(range(N_FOLDS)),
                   choices=range(N_FOLDS))
    p.add_argument("--methods", nargs="+", choices=METHODS, default=FOLD_METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--device", default=None, help="default: $DEVICE, else cuda, mps, cpu")
    p.add_argument("--results-root", type=Path, default=cfg.RESULTS_DIR / "raw" / "sdnet_folds")
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run(a.folds, a.methods, a.seeds, pick_device(a.device), a.results_root)
