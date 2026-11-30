"""Equal coreset budgets, in absolute patch counts, for PatchCore and DINO-PatchCore.

Both detectors keep coreset_ratio (0.01) of all reference patches, but
PatchCore (WideResNet-50, 28x28 = 784 patches per image) extracts 3.06 times
more patches per image than DINO-PatchCore (DINOv2 ViT-B/14 at 224, 16x16 =
256 patches), so at equal reference-image counts its memory bank holds 3.06
times more vectors. Each arm gives one detector the other's absolute budget:

    patchcore_budget_dino   PatchCore with the vector count DINO-PatchCore
                            gets from the same reference set, i.e. coreset
                            ratio 0.01 * 256 / 784
    dino_budget_patchcore   DINO-PatchCore with PatchCore's vector count,
                            i.e. coreset ratio 0.01 * 784 / 256

Everything else follows run_experiments.py: detectors from build_method with
the coreset ratio overridden, reference banks of up to 500 images drawn with
the run seed, the full test split of every target, sources and targets the
three benchmark datasets. The absolute coreset size is read from the fitted
memory bank and stored in result.json, and the run stops if it differs from
the budget.

Results: <results-root>/coreset_budget/<arm>/seed<s>/<source>__<target>/
         (default results root: results/raw)

Usage:
    python ablate_coreset_budget.py [--arms A ...] [--seeds S ...]
                                    [--device cuda|mps|cpu] [--results-root DIR]
                                    [--smoke]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import config as cfg
from common import build_dataset, cell_done, pick_device, random_subset, save_cell
from evaluate import image_level_metrics
from run_experiments import build_method, method_params

# Patches per reference image, i.e. the detector's feature-grid size.
PATCHES = {"patchcore": 28 * 28, "dino_patchcore_base": 16 * 16}
# arm -> (detector run, detector whose absolute coreset size it is given)
ARMS = {
    "patchcore_budget_dino": ("patchcore", "dino_patchcore_base"),
    "dino_budget_patchcore": ("dino_patchcore_base", "patchcore"),
}
SMOKE_N_REF = 8
SMOKE_N_TEST = 8


def budget_ratio(arm: str) -> float:
    """Coreset ratio giving the run detector the budget detector's vector count."""
    method, budget_of = ARMS[arm]
    return cfg.PATCHCORE["coreset_ratio"] * PATCHES[budget_of] / PATCHES[method]


def coreset_budget(arm: str, n_reference: int) -> int:
    """Vectors the budget detector's fit() selects from n_reference images."""
    _, budget_of = ARMS[arm]
    return max(1, int(n_reference * PATCHES[budget_of] * cfg.PATCHCORE["coreset_ratio"]))


def cell_config(arm: str, source: str, target: str, seed: int, n_reference: int,
                smoke: bool) -> dict:
    method, budget_of = ARMS[arm]
    config = {"experiment": "coreset_budget", "arm": arm, "method": method,
              "budget_of": budget_of, "source": source, "target": target, "seed": seed,
              **method_params(method),
              "coreset_ratio": budget_ratio(arm),
              "base_coreset_ratio": cfg.PATCHCORE["coreset_ratio"],
              "patches_per_image": PATCHES[method],
              "budget_patches_per_image": PATCHES[budget_of],
              "n_reference": n_reference,
              "coreset_budget": coreset_budget(arm, n_reference)}
    if smoke:
        config["smoke"] = {"n_reference": SMOKE_N_REF, "n_test": SMOKE_N_TEST}
    return config


def smoke_test_split(split, n: int):
    """n // 2 normal and n // 2 defective test images, in split order."""
    normal = [p for p, y in zip(split.image_paths, split.labels) if y == 0][: n // 2]
    defective = [p for p, y in zip(split.image_paths, split.labels) if y == 1][: n // 2]
    return normal + defective, np.array([0] * len(normal) + [1] * len(defective))


def run(arms: list[str], seeds: list[int], device: str, results_root: Path,
        smoke: bool) -> None:
    root = results_root / "coreset_budget"
    datasets = cfg.DATASETS
    print(f"device={device} arms={arms} seeds={seeds} results_root={results_root} "
          f"smoke={smoke}")
    tests = {}

    def test_split(name):
        if name not in tests:
            split = build_dataset(name).test()
            if smoke:
                tests[name] = smoke_test_split(split, SMOKE_N_TEST)
            else:
                tests[name] = (list(split.image_paths), np.array(split.labels))
        return tests[name]

    for arm in arms:
        method, budget_of = ARMS[arm]
        print(f"\n=== {arm}: {method} with the coreset size of {budget_of} "
              f"(ratio {budget_ratio(arm):.6g}) ===")
        for src in datasets:
            references = build_dataset(src).normal_train().image_paths
            for seed in seeds:
                if smoke:
                    references_run = random_subset(references, SMOKE_N_REF,
                                                   np.random.default_rng(seed))
                else:
                    references_run = references
                n_reference = min(len(references_run), cfg.PATCHCORE["max_train_images"])
                budget = coreset_budget(arm, n_reference)

                pending = []
                for tgt in datasets:
                    out_dir = root / arm / f"seed{seed}" / f"{src}__{tgt}"
                    config = cell_config(arm, src, tgt, seed, n_reference, smoke)
                    if not cell_done(out_dir, config):
                        pending.append((tgt, out_dir, config))
                if not pending:
                    print(f"  [{src}, seed {seed}] all targets done")
                    continue

                model = build_method(method, device)
                model.coreset_ratio = budget_ratio(arm)
                print(f"  fitting {method} on {src} (seed {seed}, {n_reference} images, "
                      f"budget {budget} vectors)")
                model.fit(references_run, seed=seed)
                coreset_size, coreset_dim = model.memory_bank.shape
                if coreset_size != budget:
                    raise RuntimeError(f"{arm}/{src}/seed{seed}: coreset has {coreset_size} "
                                       f"vectors, budget is {budget}")

                for tgt, out_dir, config in pending:
                    paths, labels = test_split(tgt)
                    scores = model.score(paths)
                    metrics = image_level_metrics(scores, labels)
                    save_cell(out_dir, config,
                              {"image_auroc": metrics.image_auroc,
                               "image_ap": metrics.image_ap,
                               "coreset_size": int(coreset_size),
                               "coreset_dim": int(coreset_dim),
                               "n_reference_used": int(n_reference)},
                              device, scores=scores, labels=labels, paths=paths)
                    print(f"    {src} -> {tgt}: AUROC={metrics.image_auroc:.4f}  "
                          f"AP={metrics.image_ap:.4f}  (coreset {coreset_size} vectors)")
                del model


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    p.add_argument("--seeds", nargs="+", type=int, default=cfg.SEEDS)
    p.add_argument("--device", default=None,
                   help="default: $DEVICE, else cuda, mps, cpu")
    p.add_argument("--results-root", type=Path, default=cfg.RESULTS_DIR / "raw",
                   help="directory that receives coreset_budget/ (default: results/raw)")
    p.add_argument("--smoke", action="store_true",
                   help=f"{SMOKE_N_REF} reference and {SMOKE_N_TEST} test images per "
                        f"dataset, seed 0 only unless --seeds is given")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    seeds = args.seeds
    if args.smoke and seeds == cfg.SEEDS:
        seeds = [0]
    run(args.arms, seeds, pick_device(args.device), args.results_root, args.smoke)
