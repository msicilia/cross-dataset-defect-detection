"""Crop-preserving check of DINO-PatchCore on KolektorSDD2.

DINO-PatchCore resizes every image to image_size x image_size (256) and the
DINOv2 processor then resizes the shortest edge to 256 and centre-crops 224,
so a 16-pixel border of the square frame is never seen; on KolektorSDD2
(elongated images, small defects) some defects lie wholly in that border. Arms:

    crop     the processor as shipped (resize 256, centre crop 224): the
             detector of the main benchmark
    nocrop   the processor with do_center_crop False and size 224 x 224, so the
             256 x 256 frame is resized (bicubic, the processor's resample) to
             224 x 224 and the 16 x 16 patch grid covers the whole image

Both arms are built from build_method("dino_patchcore_base") and fitted on the
reference banks of sdnet, mvtec, vision and ksdd2 (up to 500 images drawn by
fit() with the run seed, as in the main run); the target is the full
KolektorSDD2 test split. The crop arm is rerun here so the comparison is
paired within one script. Each result records the processor settings, the
patch grid and map_box().

Results: <results-root>/crop_check/<arm>/seed<s>/<source>__ksdd2/
         (default results root: results/raw)

Usage:
    python run_crop_check.py [--arms A ...] [--seeds S ...] [--device cuda|mps|cpu]
                             [--results-root DIR] [--smoke]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from transformers import AutoImageProcessor

import config as cfg
from common import build_dataset, cell_done, pick_device, random_subset, save_cell
from evaluate import image_level_metrics
from run_experiments import build_method, method_params

METHOD = "dino_patchcore_base"
BACKBONE = cfg.DINOV2_MODELS["base"]
TARGET = "ksdd2"
SOURCES = cfg.ALL_DATASETS
ARMS = ["crop", "nocrop"]
NOCROP_SIZE = 224
SMOKE_N_REF = 8
SMOKE_N_TEST = 8


def apply_arm(processor, arm: str) -> None:
    """Configure a DINOv2 image processor for the arm, in place."""
    if arm == "nocrop":
        processor.do_center_crop = False
        processor.size = {"height": NOCROP_SIZE, "width": NOCROP_SIZE}
    elif arm != "crop":
        raise ValueError(arm)


def processor_settings(processor) -> dict:
    return {"do_resize": bool(processor.do_resize), "size": dict(processor.size),
            "resample": int(processor.resample),
            "do_center_crop": bool(processor.do_center_crop),
            "crop_size": dict(processor.crop_size) if processor.do_center_crop else None}


def arm_settings(arm: str) -> dict:
    """Processor settings of an arm, from the processor the checkpoint ships with."""
    processor = AutoImageProcessor.from_pretrained(BACKBONE, use_fast=False)
    apply_arm(processor, arm)
    return processor_settings(processor)


def cell_config(arm: str, source: str, seed: int, settings: dict, smoke: bool) -> dict:
    config = {"experiment": "crop_check", "arm": arm, "method": METHOD, "source": source,
              "target": TARGET, "seed": seed, **method_params(METHOD),
              "processor": settings}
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
    root = results_root / "crop_check"
    print(f"device={device} arms={arms} seeds={seeds} results_root={results_root} "
          f"smoke={smoke}")
    test = build_dataset(TARGET).test()
    if smoke:
        paths, labels = smoke_test_split(test, SMOKE_N_TEST)
    else:
        paths, labels = list(test.image_paths), np.array(test.labels)
    settings = {arm: arm_settings(arm) for arm in arms}

    for arm in arms:
        print(f"\n=== {arm}: {settings[arm]} ===")
        for src in SOURCES:
            references = build_dataset(src).normal_train().image_paths
            for seed in seeds:
                out_dir = root / arm / f"seed{seed}" / f"{src}__{TARGET}"
                config = cell_config(arm, src, seed, settings[arm], smoke)
                if cell_done(out_dir, config):
                    print(f"  [{src}, seed {seed}] done")
                    continue
                references_run = (random_subset(references, SMOKE_N_REF,
                                                np.random.default_rng(seed))
                                  if smoke else references)

                model = build_method(METHOD, device)
                apply_arm(model.processor, arm)
                if processor_settings(model.processor) != settings[arm]:
                    raise RuntimeError(f"processor settings differ from {settings[arm]}: "
                                       f"{processor_settings(model.processor)}")
                print(f"  fitting on {src} (seed {seed})")
                model.fit(references_run, seed=seed)
                scores = model.score(paths)
                metrics = image_level_metrics(scores, labels)
                n_patches = len(model._extract_patches(paths[:1]))
                save_cell(out_dir, config,
                          {"image_auroc": metrics.image_auroc,
                           "image_ap": metrics.image_ap,
                           "coreset_size": int(model.memory_bank.shape[0]),
                           "patches_per_image": int(n_patches),
                           "map_box": list(model.map_box())},
                          device, scores=scores, labels=labels, paths=paths)
                print(f"    {src} -> {TARGET}: AUROC={metrics.image_auroc:.4f}  "
                      f"AP={metrics.image_ap:.4f}  patches/image={n_patches}  "
                      f"map_box={model.map_box()}")
                del model


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--seeds", nargs="+", type=int, default=cfg.SEEDS)
    p.add_argument("--device", default=None,
                   help="default: $DEVICE, else cuda, mps, cpu")
    p.add_argument("--results-root", type=Path, default=cfg.RESULTS_DIR / "raw",
                   help="directory that receives crop_check/ (default: results/raw)")
    p.add_argument("--smoke", action="store_true",
                   help=f"{SMOKE_N_REF} reference and {SMOKE_N_TEST} test images, "
                        f"seed 0 only unless --seeds is given")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    seeds = args.seeds
    if args.smoke and seeds == cfg.SEEDS:
        seeds = [0]
    run(args.arms, seeds, pick_device(args.device), args.results_root, args.smoke)
