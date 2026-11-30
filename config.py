"""Configuration shared by all experiments."""
from pathlib import Path

# ── datasets ──────────────────────────────────────────────────────────────────
DATA_ROOT = Path("data")

DATASET_PATHS = {
    "sdnet":  DATA_ROOT / "sdnet2018",
    "mvtec":  DATA_ROOT / "mvtec_anomaly_detection",
    "vision": DATA_ROOT / "vision_dataset",
    "ksdd2":  DATA_ROOT / "kolektorsdd2",
}
# Photograph folds of SDNET2018 (preprocess.py --sdnet-folds, run_sdnet_folds.py):
# <root>/fold<k>/ is a dataset root with manifests and links to the images.
SDNET_FOLDS_ROOT = DATA_ROOT / "sdnet2018_folds"
# The benchmark datasets. Every analysis of the main matrix uses these three.
DATASETS = ["sdnet", "mvtec", "vision"]
# External validation dataset: scored against the benchmark datasets in both
# directions, and reported separately from the main matrix.
EXTERNAL_DATASETS = ["ksdd2"]
ALL_DATASETS = DATASETS + EXTERNAL_DATASETS

# Two metallic objects (metal_nut, screw) and three flat textures.
MVTEC_CATEGORIES = ["metal_nut", "screw", "tile", "wood", "grid"]
# All MVTec AD categories, for the morphology-versus-material experiment
# (run_morphology.py); preprocess.py writes their manifests separately
# (manifest_all_*.json), so the benchmark manifests keep MVTEC_CATEGORIES only.
MVTEC_ALL_CATEGORIES = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut",
                        "leather", "metal_nut", "pill", "screw", "tile", "toothbrush",
                        "transistor", "wood", "zipper"]

# The VISION metallic subsets used.
VISION_CATEGORIES = ["Casting", "Ring", "Screw", "Cylinder"]

# ── models ────────────────────────────────────────────────────────────────────
DINOV2_MODELS = {
    "small": "facebook/dinov2-small",   # ViT-S/14
    "base":  "facebook/dinov2-base",    # ViT-B/14
    "large": "facebook/dinov2-large",   # ViT-L/14
}
CLIP_MODEL = "openai/clip-vit-large-patch14"

# ── detectors ─────────────────────────────────────────────────────────────────
PATCHCORE = {
    # PatchCore, DINO-PatchCore: fraction of all reference patches kept.
    "coreset_ratio":    0.01,
    # All reference-based detectors (PatchCore, DINO-PatchCore, SPADE, PaDiM,
    # WinCLIP+): reference images drawn per source bank.
    "max_train_images": 500,
    # DINO-PatchCore: square resize before the processor's crop; also the frame
    # of the VISION masks (vision_masks.py).
    "image_size":       256,
    # PatchCore, SPADE, PaDiM (WideResNet-50) and DINO-PatchCore.
    "batch_size":       32,
}

CLIP_ZS = {
    "image_size": 224,
    "batch_size": 64,
    # Prompt pairs per defect category: (positive, negative). The image score
    # is the largest positive-class probability over all pairs.
    "prompts": {
        "crack": [
            ("a photo of a concrete wall with a crack",
             "a photo of a smooth intact concrete wall"),
            ("structural damage: crack on a building surface",
             "undamaged building surface"),
            ("a hairline crack on concrete",
             "pristine concrete surface with no defects"),
        ],
        "spalling": [
            ("concrete surface with spalling and exposed aggregate",
             "smooth concrete surface"),
            ("deteriorated concrete: chunks falling off",
             "well-maintained concrete wall"),
        ],
        "corrosion": [
            ("corroded metal surface with rust",
             "clean unpainted metal surface"),
            ("rusty metal component with corrosion stains",
             "intact metal surface"),
        ],
        "staining": [
            ("concrete wall with humidity stains and efflorescence",
             "dry clean concrete wall"),
        ],
    },
}

# SPADE: k nearest reference images averaged for the image score (Cohen and
# Hoshen use k=50; capped at the reference set size).
SPADE = {"k": 50}

# PaDiM: n_dims random feature channels per patch position (the covariance of
# each position needs more reference images than channels); eps is the
# covariance regulariser as a fraction of the mean per-channel variance.
PADIM = {"n_dims": 200, "eps": 0.01}

# WinCLIP: each image expands to 1 + 4 + 9 = 14 windows, so the CLIP batch is
# 14 times this.
WINCLIP = {"batch_size": 8}

# ── experiments ───────────────────────────────────────────────────────────────
SEEDS = [0, 1, 2, 3, 4]
# Seed-sufficiency check (analyze_seeds.py): five further seeds of the main
# matrix for the detectors below. The tables use SEEDS only.
EXTRA_SEEDS = [5, 6, 7, 8, 9]
EXTRA_SEED_METHODS = ["dino_patchcore_base", "patchcore", "spade", "padim"]
SUBSET_SEEDS = [0, 1, 2]     # mixed-source and reference-set-size experiments
CONFOUNDER_SEEDS = [0, 1, 2, 3, 4]   # confounder ablation
# Label-stratified cap on target test sets in the contamination, proportion,
# MVTec-split, morphology and confounder experiments; only SDNET2018 exceeds it.
MAX_TEST = 2000
RESULTS_DIR = Path("results")
