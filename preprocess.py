"""Split manifests and dataset statistics.

Writes to each dataset root:
  manifest_train.json   defect-free reference images
  manifest_test.json    test images with labels (0 normal, 1 defective)
  stats.json            image counts and an image-size summary

Splits:
  sdnet   Split by photograph, so that no original photograph contributes
          patches to both the reference and the test set. Every SDNET2018
          patch is named <photo>-<k>.jpg (a few <photo>-<k>_2.jpg), where
          <photo> identifies the 4032x3024 photograph it was cut from. Within
          each subset (walls W, decks D, pavements P) the photographs are
          sorted by id, shuffled with one random.Random(seed) and split 80/20.
          The reference set is the uncracked patches of the 80% photographs;
          the test set is every patch, cracked or not, of the 20%
          photographs, shuffled with the same generator. Seed 0.
          --sdnet-split patch gives a patch-level split (uncracked and cracked
          patches each shuffled and split 80/20, pooled over the subsets),
          used only to quantify the effect of grouped splitting.
  mvtec   Official split for config.MVTEC_CATEGORIES: train/good as reference
          images, test/ as test set, with the ground_truth/ mask paths. The same
          for config.MVTEC_ALL_CATEGORIES in manifest_all_*.json and
          all_stats.json (morphology experiment only).
          MVTec AD is downloaded manually (see setup_data.sh).
  vision  Per category of config.VISION_CATEGORIES, in that order, one
          numpy default_rng(seed) draws 80% of the images listed in
          inference/_annotations.coco.json as reference images (kept in COCO
          file order) and leaves the rest as normal test images; the
          generator is consumed once per category that has inference/. The
          images of train/ and then val/ are the defective test images. Seed 0.
  ksdd2   Official split: the train/ images with an empty ground-truth mask
          as reference images, all of test/ as test set (label 1 where the
          mask is non-empty, with its mask path). The release's one duplicate,
          train/"10301 (copy).png", is skipped.

Usage:
  python preprocess.py [--datasets sdnet mvtec vision ksdd2]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import config as cfg

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
STATS_SAMPLE = 500


def _images(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*") if p.suffix.lower() in IMG_EXTS)


def _relative(path: Path, root: Path) -> str:
    return str(path.relative_to(root))


def _save_manifest(path: Path, records: list[dict]) -> None:
    with open(path, "w") as f:
        json.dump(records, f, indent=2)
    print(f"  wrote {path} ({len(records)} records)")


def _save_stats(path: Path, stats: dict) -> None:
    with open(path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  wrote {path}")


def _image_stats(paths: list[Path], seed: int = 0) -> dict:
    """Width and height summary over a seeded sample of up to STATS_SAMPLE images."""
    sample = random.Random(seed).sample(paths, min(STATS_SAMPLE, len(paths)))
    sizes = [Image.open(p).size for p in sample]
    widths, heights = [w for w, _ in sizes], [h for _, h in sizes]
    return {
        "width":  {"min": min(widths),  "max": max(widths),  "mean": sum(widths) // len(widths)},
        "height": {"min": min(heights), "max": max(heights), "mean": sum(heights) // len(heights)},
        "sampled": len(sample),
    }


def _available(root: Path, categories: list[str]) -> list[str]:
    present = {p.name for p in root.iterdir() if p.is_dir()}
    missing = [c for c in categories if c not in present]
    if missing:
        print(f"  WARNING: categories not found: {missing}")
    return [c for c in categories if c in present]


# ── SDNET2018 ─────────────────────────────────────────────────────────────────

SDNET_SUBSETS = {"W": ("CW", "UW"), "D": ("CD", "UD"), "P": ("CP", "UP")}
# <photo>-<k>.jpg, or <photo>-<k>_<n>.jpg for the 17 duplicated names.
_SDNET_PATCH = re.compile(r"^(\d+)-\d+(?:_\d+)?\.jpg$", re.IGNORECASE)


def sdnet_photograph(path: Path) -> str:
    """'<subset>/<photo>' of a patch, e.g. 'W/7116' for W/UW/7116-19.jpg.

    Photograph ids are only unique within a subset, so the subset letter is
    part of the key."""
    m = _SDNET_PATCH.match(path.name)
    if m is None:
        raise ValueError(f"not an SDNET2018 patch name: {path}")
    return f"{path.parent.parent.name}/{m.group(1)}"


def preprocess_sdnet(root: Path, train_ratio: float = 0.8, seed: int = 0,
                     split_by: str = "photo") -> bool:
    print(f"SDNET2018 (split by {split_by})")
    if not root.exists():
        print(f"  SKIP: {root} not found")
        return False
    if split_by not in ("photo", "patch"):
        raise ValueError(f"split_by must be 'photo' or 'patch', got {split_by!r}")

    per_subset: dict[str, tuple[list[Path], list[Path]]] = {}
    all_normal: list[Path] = []
    all_cracked: list[Path] = []
    for folder, (crack_dir, normal_dir) in SDNET_SUBSETS.items():
        cracked: list[Path] = []
        normal: list[Path] = []
        for name, bucket in ((crack_dir, cracked), (normal_dir, normal)):
            d = root / folder / name
            if not d.exists():
                print(f"  WARNING: {d} not found")
                continue
            imgs = _images(d)
            print(f"  {folder}/{name}: {len(imgs)} images")
            bucket += imgs
        per_subset[folder] = (normal, cracked)
        all_normal += normal
        all_cracked += cracked
    if not all_normal or not all_cracked:
        print("  SKIP: no images")
        return False

    rng = random.Random(seed)

    def split(items):
        s = items[:]
        rng.shuffle(s)
        cut = int(len(s) * train_ratio)
        return s[:cut], s[cut:]

    if split_by == "patch":
        train_normal, test_normal = split(all_normal)
        _, test_cracked = split(all_cracked)
        photo_stats = {}
    else:
        train_normal, test_normal, test_cracked = [], [], []
        photo_stats = {}
        for folder, (normal, cracked) in per_subset.items():
            photos = sorted({sdnet_photograph(p) for p in normal + cracked})
            train_photos, test_photos = split(photos)
            test_set = set(test_photos)
            train_normal += [p for p in normal if sdnet_photograph(p) not in test_set]
            test_normal += [p for p in normal if sdnet_photograph(p) in test_set]
            test_cracked += [p for p in cracked if sdnet_photograph(p) in test_set]
            photo_stats[folder] = {"photographs": len(photos),
                                   "reference_photographs": len(train_photos),
                                   "test_photographs": len(test_photos)}
            print(f"  {folder}: {len(photos)} photographs, "
                  f"{len(train_photos)} reference / {len(test_photos)} test")
        shared = ({sdnet_photograph(p) for p in train_normal}
                  & {sdnet_photograph(p) for p in test_normal + test_cracked})
        assert not shared, f"photographs in both splits: {sorted(shared)[:5]}"
    # The unused cracked patches of the reference photographs are dropped: a
    # reference set holds defect-free images only.

    train_records = [{"path": _relative(p, root), "label": 0, "mask": None}
                     for p in train_normal]
    test_records = (
        [{"path": _relative(p, root), "label": 0, "mask": None} for p in test_normal]
        + [{"path": _relative(p, root), "label": 1, "mask": None} for p in test_cracked])
    rng.shuffle(test_records)

    stats = {
        "total": len(all_normal) + len(all_cracked),
        "normal": len(all_normal),
        "cracked": len(all_cracked),
        "train_normal": len(train_normal),
        "test_normal": len(test_normal),
        "test_cracked": len(test_cracked),
        "train_ratio": train_ratio,
        "seed": seed,
        "split_by": split_by,
        "photographs": photo_stats,
        "has_pixel_masks": False,
        "image_stats": _image_stats(all_normal + all_cracked),
    }
    _save_manifest(root / "manifest_train.json", train_records)
    _save_manifest(root / "manifest_test.json", test_records)
    _save_stats(root / "stats.json", stats)
    return True


# ── MVTec AD ──────────────────────────────────────────────────────────────────

def preprocess_mvtec(root: Path, categories: list[str], prefix: str = "") -> bool:
    """Writes manifest_<prefix>train/test.json and <prefix>stats.json."""
    print(f"MVTec AD ({len(categories)} categories)")
    if not root.exists():
        print(f"  SKIP: {root} not found (manual download, see setup_data.sh)")
        return False
    use_cats = _available(root, categories)
    if not use_cats:
        print("  SKIP: no categories found")
        return False

    train_records: list[dict] = []
    test_records: list[dict] = []
    for cat in use_cats:
        good_train = root / cat / "train" / "good"
        if not good_train.exists():
            print(f"  WARNING: {good_train} not found, skipping {cat}")
            continue
        train_imgs = _images(good_train)
        train_records += [{"path": _relative(p, root), "label": 0, "mask": None,
                           "category": cat} for p in train_imgs]

        n_defect = 0
        gt_dir = root / cat / "ground_truth"
        for split_dir in sorted((root / cat / "test").iterdir()):
            is_normal = split_dir.name == "good"
            for p in _images(split_dir):
                mask = None
                if not is_normal:
                    m = gt_dir / split_dir.name / f"{p.stem}_mask.png"
                    mask = _relative(m, root) if m.exists() else None
                    n_defect += 1
                test_records.append({"path": _relative(p, root),
                                     "label": 0 if is_normal else 1,
                                     "mask": mask, "category": cat})
        print(f"  {cat}: {len(train_imgs)} reference | {n_defect} test-defective")

    stats = {
        "categories": use_cats,
        "train_normal": len(train_records),
        "test_normal": sum(r["label"] == 0 for r in test_records),
        "test_defective": sum(r["label"] == 1 for r in test_records),
        "has_pixel_masks": True,
        "image_stats": _image_stats([root / r["path"] for r in train_records + test_records]),
    }
    _save_manifest(root / f"manifest_{prefix}train.json", train_records)
    _save_manifest(root / f"manifest_{prefix}test.json", test_records)
    _save_stats(root / f"{prefix}stats.json", stats)
    return True


# ── VISION ────────────────────────────────────────────────────────────────────

def _coco_images(split_dir: Path) -> list[Path]:
    """Existing images listed in a split directory's COCO file, in file order."""
    with open(split_dir / "_annotations.coco.json") as f:
        coco = json.load(f)
    return [split_dir / img["file_name"] for img in coco["images"]
            if (split_dir / img["file_name"]).exists()]


def preprocess_vision(root: Path, categories: list[str], train_ratio: float = 0.8,
                      seed: int = 0) -> bool:
    print("VISION")
    if not root.exists():
        print(f"  SKIP: {root} not found (see setup_data.sh)")
        return False
    use_cats = _available(root, categories)
    if not use_cats:
        print("  SKIP: no categories found")
        return False

    def records(paths: list[Path], cat: str, label: int) -> list[dict]:
        return [{"path": _relative(p, root), "label": label, "mask": None,
                 "category": cat} for p in paths]

    rng = np.random.default_rng(seed)
    train_records: list[dict] = []
    test_records: list[dict] = []
    for cat in use_cats:
        reference: list[Path] = []
        normal_test: list[Path] = []
        inference_dir = root / cat / "inference"
        if inference_dir.exists():
            normal = _coco_images(inference_dir)
            idx = rng.choice(len(normal), int(train_ratio * len(normal)), replace=False)
            chosen = set(idx.tolist())
            reference = [normal[i] for i in sorted(idx)]
            normal_test = [p for i, p in enumerate(normal) if i not in chosen]
        defective = [p for split in ("train", "val") if (root / cat / split).exists()
                     for p in _coco_images(root / cat / split)]
        train_records += records(reference, cat, 0)
        test_records += records(normal_test, cat, 0) + records(defective, cat, 1)
        print(f"  {cat}: {len(reference)} reference | {len(normal_test)} test-normal "
              f"| {len(defective)} test-defective")

    stats = {
        "categories": use_cats,
        "train_normal": len(train_records),
        "test_total": len(test_records),
        "test_defective": sum(r["label"] == 1 for r in test_records),
        "has_pixel_masks": True,
        "mask_note": "COCO polygon annotations; manifest mask fields are null and "
                     "vision_masks.py rasterises the polygons",
        "image_stats": _image_stats([root / r["path"] for r in train_records + test_records]),
    }
    _save_manifest(root / "manifest_train.json", train_records)
    _save_manifest(root / "manifest_test.json", test_records)
    _save_stats(root / "stats.json", stats)
    return True


# ── KolektorSDD2 ──────────────────────────────────────────────────────────────

def preprocess_ksdd2(root: Path) -> bool:
    print("KolektorSDD2")
    if not root.exists():
        print(f"  SKIP: {root} not found (see setup_data.sh)")
        return False

    def records(split: str) -> list[dict]:
        out = []
        for p in sorted((root / split).glob("*.png")):
            if not p.stem.isdigit():       # <id>_GT.png and the duplicate
                continue
            gt = root / split / f"{p.stem}_GT.png"
            defective = bool(np.asarray(Image.open(gt)).max() > 0)
            out.append({"path": _relative(p, root), "label": int(defective),
                        "mask": _relative(gt, root) if defective else None})
        return out

    train_all = records("train")
    train_records = [r for r in train_all if r["label"] == 0]
    test_records = records("test")
    print(f"  {len(train_records)} reference ({len(train_all) - len(train_records)} "
          f"defective train images unused) | {len(test_records)} test, "
          f"{sum(r['label'] for r in test_records)} defective")

    stats = {
        "train_normal": len(train_records),
        "train_defective_unused": len(train_all) - len(train_records),
        "test_normal": sum(r["label"] == 0 for r in test_records),
        "test_defective": sum(r["label"] == 1 for r in test_records),
        "has_pixel_masks": True,
        "image_stats": _image_stats([root / r["path"] for r in train_all + test_records]),
    }
    _save_manifest(root / "manifest_train.json", train_records)
    _save_manifest(root / "manifest_test.json", test_records)
    _save_stats(root / "stats.json", stats)
    return True


def preprocess_sdnet_folds(root: Path, out_root: Path, n_folds: int = 5,
                           seed: int = 0) -> bool:
    """Photograph folds of SDNET2018 for the five-fold check of the test sample.

    The photographs of each subset are shuffled exactly as in preprocess_sdnet
    (one random.Random(seed) over the subsets in SDNET_SUBSETS order) and cut
    into n_folds consecutive blocks; the last block is the test split of the
    main run. Fold k uses block k as test photographs (all their patches) and
    the uncracked patches of the other photographs as reference. Each fold is a
    dataset root <out_root>/fold<k>/ holding the manifests and symbolic links to
    the image directories, so the SDNET loader reads it unchanged.
    """
    print(f"SDNET2018 photograph folds ({n_folds})")
    if not root.exists():
        print(f"  SKIP: {root} not found")
        return False
    rng = random.Random(seed)
    per_subset = {}
    for folder, (crack_dir, normal_dir) in SDNET_SUBSETS.items():
        normal = _images(root / folder / normal_dir)
        cracked = _images(root / folder / crack_dir)
        photos = sorted({sdnet_photograph(p) for p in normal + cracked})
        rng.shuffle(photos)                      # same sequence as preprocess_sdnet
        n = len(photos)
        blocks = [photos[int(n * k / n_folds):int(n * (k + 1) / n_folds)]
                  for k in range(n_folds)]
        assert blocks[-1] == photos[int(n * 0.8):] or n_folds != 5
        per_subset[folder] = (normal, cracked, blocks)

    for k in range(n_folds):
        fold_root = out_root / f"fold{k}"
        fold_root.mkdir(parents=True, exist_ok=True)
        train_normal, test_normal, test_cracked, photo_stats = [], [], [], {}
        for folder, (normal, cracked, blocks) in per_subset.items():
            link = fold_root / folder
            if not link.is_symlink():
                link.symlink_to((root / folder).resolve())
            test_set = set(blocks[k])
            train_normal += [p for p in normal if sdnet_photograph(p) not in test_set]
            test_normal += [p for p in normal if sdnet_photograph(p) in test_set]
            test_cracked += [p for p in cracked if sdnet_photograph(p) in test_set]
            photo_stats[folder] = {"photographs": sum(len(b) for b in blocks),
                                   "test_photographs": len(blocks[k]),
                                   "test_photograph_ids": sorted(test_set)}
        shared = ({sdnet_photograph(p) for p in train_normal}
                  & {sdnet_photograph(p) for p in test_normal + test_cracked})
        assert not shared, f"fold {k}: photographs in both splits: {sorted(shared)[:5]}"
        train_records = [{"path": _relative(p, root), "label": 0, "mask": None}
                         for p in train_normal]
        test_records = (
            [{"path": _relative(p, root), "label": 0, "mask": None} for p in test_normal]
            + [{"path": _relative(p, root), "label": 1, "mask": None} for p in test_cracked])
        print(f"  fold {k}: {len(train_normal)} reference, "
              f"{len(test_normal)} + {len(test_cracked)} test")
        _save_manifest(fold_root / "manifest_train.json", train_records)
        _save_manifest(fold_root / "manifest_test.json", test_records)
        _save_stats(fold_root / "stats.json", {
            "fold": k, "n_folds": n_folds, "seed": seed, "split_by": "photo",
            "source_root": str(root),
            "train_normal": len(train_normal), "test_normal": len(test_normal),
            "test_cracked": len(test_cracked), "photographs": photo_stats})
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--datasets", nargs="+", choices=cfg.ALL_DATASETS, default=cfg.ALL_DATASETS)
    p.add_argument("--sdnet-split", choices=("photo", "patch"), default="photo",
                   help="SDNET2018 split unit (default photo; patch only for the "
                        "grouped-splitting comparison)")
    p.add_argument("--sdnet-folds", type=int, default=0, metavar="K",
                   help="also write K photograph folds of SDNET2018 under "
                        "data/sdnet2018_folds/ (run_sdnet_folds.py)")
    args = p.parse_args()

    ready = {}
    if "sdnet" in args.datasets:
        ready["sdnet"] = preprocess_sdnet(cfg.DATASET_PATHS["sdnet"], split_by=args.sdnet_split)
        if args.sdnet_folds:
            ready["sdnet"] &= preprocess_sdnet_folds(
                cfg.DATASET_PATHS["sdnet"], cfg.SDNET_FOLDS_ROOT, n_folds=args.sdnet_folds)
    if "mvtec" in args.datasets:
        ready["mvtec"] = preprocess_mvtec(cfg.DATASET_PATHS["mvtec"], cfg.MVTEC_CATEGORIES)
        ready["mvtec"] &= preprocess_mvtec(cfg.DATASET_PATHS["mvtec"],
                                           cfg.MVTEC_ALL_CATEGORIES, prefix="all_")
    if "vision" in args.datasets:
        ready["vision"] = preprocess_vision(cfg.DATASET_PATHS["vision"], cfg.VISION_CATEGORIES)
    if "ksdd2" in args.datasets:
        ready["ksdd2"] = preprocess_ksdd2(cfg.DATASET_PATHS["ksdd2"])

    missing = [name for name, ok in ready.items() if not ok]
    if missing:
        sys.exit(f"not ready: {', '.join(missing)} (see setup_data.sh)")
    print("all datasets ready")


if __name__ == "__main__":
    main()
