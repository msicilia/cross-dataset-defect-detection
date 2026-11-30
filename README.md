# Cross-dataset defect detection benchmark

Code for a benchmark of cross-dataset generalisation in unsupervised visual
defect detection. Seven detectors (PatchCore, DINO-PatchCore, SPADE, PaDiM,
two WinCLIP-style detectors and CLIP-ZS) model normality from defect-free
reference images of one source dataset, or use no reference images, and are
evaluated on the test splits of SDNET2018, MVTec AD and VISION, with an
external validation on KolektorSDD2. Further experiments vary the backbone,
the composition and size of the reference set, the MVTec AD categories, the
coreset budget, the WinCLIP-style fusion weight and the image preprocessing,
and measure localisation, operating points and cost.

Release `v3.0-access` is the code that produced the results of the paper.
Every result is reproduced by `reproduce.sh` from this commit, except the
"Patch" column of the SDNET2018 fold table (see Reproduction).

## Environment

Python 3.12. The results were produced with the exact versions in
`requirements.txt` (torch 2.13.0, torchvision 0.28.0, transformers 4.57.6,
numpy 2.5.1, scikit-learn 1.9.0) on an Apple-silicon machine (`mps` device);
`pyproject.toml` gives the loosest versions the code is known to run with.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

All scripts are run from this directory with the `python` of the active
environment. Pretrained weights (DINOv2 ViT-S/B/L-14, CLIP ViT-L/14,
WideResNet-50) are downloaded on first use into the Hugging Face and torch
caches; once cached, `HF_HUB_OFFLINE=1` avoids network access.

## Data

```bash
bash setup_data.sh
```

The script downloads VISION (Hugging Face) and KolektorSDD2 (data.vicos.si),
prints download instructions for SDNET2018 and MVTec AD (both manual), and
checks the file counts of all four under `data/`. Dataset locations and the
categories used are set in `config.py`.

## Splits

`splits/` holds the exact split manifests of every result in the paper, with
their SHA-256 hashes and the rules that draw them (`splits/README.md`).
`reproduce.sh data` regenerates them byte-for-byte from the dataset releases.

## Detector parameters and prompts

All detector parameters are in `config.py`: the reference cap (500 images per
bank, drawn with the run seed), the coreset ratio (1% of the reference patches;
3,920 vectors for PatchCore and 1,280 for DINO-PatchCore at 500 images), the
DINOv2 and CLIP checkpoints, SPADE's `k`, PaDiM's channel count and covariance
regulariser, the WinCLIP-style window batch, the seeds of every experiment and
the complete positive–negative prompt pairs of CLIP-ZS and the WinCLIP-style
detectors. Input size and backbone layers are set in `methods/`.

## Reproduction

```bash
./reproduce.sh            # all stages
./reproduce.sh analysis   # one or more stages
```

Stages, in order: `data` (split manifests, SDNET2018 folds, VISION masks),
`benchmark`, `experiments` and `analysis` (the statistics and figures reported
in the paper). Each step appends to `results/logs/<step>.log`. Per-cell results are
written to `results/raw/<result set>/.../{result.json,scores.npz}`; complete
cells are not recomputed, so an interrupted run resumes at the first
incomplete result cell. The analysis scripts write one JSON file per analysis
under `results/` and the figures under `results/figures/`.

The "Patch" column of the SDNET2018 fold table compares the photograph split
with a split by patch. It is not part of `reproduce.sh`, because the patch
split rewrites the SDNET2018 manifests and its result cells have the same
paths and configuration as those of the main run, so one would be silently
reused for the other. To reproduce it, use a separate copy of this repository
with its own copy of `data/sdnet2018` (the other datasets can be linked from
this repository's `data/`):

```bash
python preprocess.py --datasets sdnet --sdnet-split patch
python run_experiments.py --methods patchcore dino_patchcore_base spade padim --seeds 0
```

then, in this repository, `python analyze_sdnet_folds.py --patch-split <copy>/results/raw`.
