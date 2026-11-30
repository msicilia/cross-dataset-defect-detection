"""Morphology versus material: transfer between six groups of images.

Groups, each used as source and as target:
    sdnet           SDNET2018                                  flat surface, non-metallic
    mvtec_tex       MVTec AD carpet, grid, leather, tile, wood flat surface, non-metallic
    ksdd2           KolektorSDD2                               flat surface, metallic
    mvtec_metal     MVTec AD metal_nut, screw                  object, metallic
    mvtec_nonmetal  MVTec AD bottle, capsule, hazelnut, pill,  object, non-metallic
                    toothbrush
    vision          VISION Casting, Ring, Screw, Cylinder      object, metallic

MVTec AD's cable, transistor and zipper combine metallic and non-metallic parts
and are left out. The two partitions compared by analyze_morphology.py,
morphology (surface / object) and material (metallic / non-metallic), each
split the six groups three against three.

For each detector of METHODS, (source, target) and seed, the detector is
built as in run_experiments.py, fitted on the source's defect-free reference
images (at most PATCHCORE["max_train_images"], drawn with the seed) and scores
the target test split, label-stratified to at most --max-test images with the
seed (as in run_mvtec_split.py).

Results: results/raw/<method>_morphology/<source>__<target>/seed<s>/

Usage:
    python run_morphology.py [--methods M ...] [--seeds S ...] [--max-test N]
                             [--device cuda|mps|cpu]
"""
from __future__ import annotations

import argparse

import config as cfg
from common import build_dataset, cell_done, pick_device, save_cell, stratified_test
from datasets import MVTecDataset
from evaluate import image_level_metrics
from run_experiments import build_method, method_params

METHODS = ["dino_patchcore_base", "patchcore", "spade", "padim"]
MVTEC_GROUPS = {
    "mvtec_tex": ["carpet", "grid", "leather", "tile", "wood"],
    "mvtec_metal": ["metal_nut", "screw"],
    "mvtec_nonmetal": ["bottle", "capsule", "hazelnut", "pill", "toothbrush"],
}
GROUPS = ["sdnet", "mvtec_tex", "ksdd2", "mvtec_metal", "mvtec_nonmetal", "vision"]
PARTITIONS = {
    "morphology": [["sdnet", "mvtec_tex", "ksdd2"],
                   ["mvtec_metal", "mvtec_nonmetal", "vision"]],
    "material": [["ksdd2", "mvtec_metal", "vision"],
                 ["sdnet", "mvtec_tex", "mvtec_nonmetal"]],
}


def build_group(name: str):
    if name in MVTEC_GROUPS:
        return MVTecDataset(cfg.DATASET_PATHS["mvtec"], categories=MVTEC_GROUPS[name],
                            all_categories=True)
    return build_dataset(name)


def cell_config(method: str, source: str, target: str, seed: int,
                max_test: int | None) -> dict:
    return {"experiment": "morphology", "method": method, "source": source,
            "target": target, "seed": seed, "max_test": max_test,
            "groups": {g: MVTEC_GROUPS.get(g, g) for g in (source, target)},
            **method_params(method)}


def run(methods: list[str], seeds: list[int], max_test: int | None, device: str) -> None:
    print(f"device={device} methods={methods} seeds={seeds} max_test={max_test}")
    for method in methods:
        root = cfg.RESULTS_DIR / "raw" / f"{method}_morphology"
        print(f"\n=== {method} ===")
        for seed in seeds:
            targets = {}
            for src in GROUPS:
                pending = []
                for tgt in GROUPS:
                    out_dir = root / f"{src}__{tgt}" / f"seed{seed}"
                    config = cell_config(method, src, tgt, seed, max_test)
                    if not cell_done(out_dir, config):
                        pending.append((tgt, out_dir, config))
                if not pending:
                    print(f"  [seed {seed}] {src}: all targets done")
                    continue

                references = build_group(src).normal_train().image_paths
                print(f"  [seed {seed}] {src}: fitting ({len(references)} candidate images)")
                model = build_method(method, device)
                model.fit(references, seed=seed)

                for tgt, out_dir, config in pending:
                    if tgt not in targets:
                        targets[tgt] = stratified_test(build_group(tgt).test(), max_test, seed)
                    paths, labels = targets[tgt]
                    scores = model.score(paths)
                    metrics = image_level_metrics(scores, labels)
                    save_cell(out_dir, config,
                              {"image_auroc": metrics.image_auroc,
                               "image_ap": metrics.image_ap},
                              device, scores=scores, labels=labels, paths=paths)
                    print(f"    {src} -> {tgt}: AUROC={metrics.image_auroc:.4f}")
                del model


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--seeds", nargs="+", type=int, default=cfg.SEEDS)
    ap.add_argument("--max-test", type=int, default=cfg.MAX_TEST,
                    help="stratified cap on each target test split; 0 = no cap")
    ap.add_argument("--device", default=None,
                    help="default: $DEVICE, else cuda, mps, cpu")
    a = ap.parse_args()
    run(a.methods, a.seeds, a.max_test or None, pick_device(a.device))
