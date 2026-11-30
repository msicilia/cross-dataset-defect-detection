#!/usr/bin/env bash
# Reproduces the results of the paper.
#
# Usage:  ./reproduce.sh [STAGE ...]
#   data         split manifests and VISION masks
#   benchmark    cross-dataset benchmark (seven detectors) and backbone ablation
#   experiments  mixed-source, MVTec split, reference-set size, contamination,
#                proportions, confounders, localisation, cost, SDNET2018 folds,
#                coreset budget, fusion weight, crop check
#   analysis     statistics and figures reported in the paper
#   all          every stage above, in order (default)
#
# Uses the `python` of the active environment, or the interpreter given in
# PYTHON (see README.md), and expects the datasets under data/ (see
# setup_data.sh). DEVICE selects the device for the experiment scripts: auto
# (default: cuda, then mps, then cpu), cuda, mps or cpu. Each step writes
# results/logs/<step>.log, appending to earlier logs. Complete result cells
# are not recomputed, so an interrupted run resumes at the first incomplete one.
set -euo pipefail

# On macOS, keep the machine from sleeping for the duration of the run.
if [[ "$(uname)" == "Darwin" && -z "${REPRODUCE_AWAKE:-}" ]] && command -v caffeinate >/dev/null; then
  export REPRODUCE_AWAKE=1
  exec caffeinate -ims "$0" "$@"
fi

cd "$(dirname "$0")"

export DEVICE="${DEVICE:-auto}"
PYTHON="${PYTHON:-python}"
LOG_DIR=results/logs

# Logs are appended, so those of an interrupted run are kept on resume.
step() {
  local name=$1
  shift
  echo "[$(date '+%F %T')] $name: $*"
  echo "=== $(date '+%F %T') $*" >> "$LOG_DIR/$name.log"
  "$@" 2>&1 | tee -a "$LOG_DIR/$name.log"
}

stage_data() {
  # Split manifests of the four datasets and the five SDNET2018 photograph folds.
  step preprocess "$PYTHON" preprocess.py --sdnet-folds 5
  step vision_masks "$PYTHON" vision_masks.py
}

stage_benchmark() {
  step run_experiments "$PYTHON" run_experiments.py
  # External validation: adds only the cells with KolektorSDD2 as source or target.
  step run_experiments_external "$PYTHON" run_experiments.py \
    --datasets sdnet mvtec vision ksdd2
  # Seed-sufficiency check: five further seeds for the four fast detectors.
  step run_experiments_extra_seeds "$PYTHON" run_experiments.py \
    --methods dino_patchcore_base spade padim patchcore --seeds 5 6 7 8 9
  step run_experiments_backbones "$PYTHON" run_experiments.py \
    --methods dino_patchcore_small dino_patchcore_large
  step ablate_spade_layers "$PYTHON" ablate_spade_layers.py
}

stage_experiments() {
  step run_mixed_source "$PYTHON" run_mixed_source.py
  step run_mvtec_split "$PYTHON" run_mvtec_split.py
  step run_morphology "$PYTHON" run_morphology.py
  step run_fewshot "$PYTHON" run_fewshot.py
  step run_contamination "$PYTHON" run_contamination.py
  step run_proportions "$PYTHON" run_proportions.py
  step run_confounders "$PYTHON" run_confounders.py
  step run_localisation "$PYTHON" run_localisation.py
  step measure_cost "$PYTHON" measure_cost.py
  step run_sdnet_folds "$PYTHON" run_sdnet_folds.py
  step ablate_coreset_budget "$PYTHON" ablate_coreset_budget.py
  step ablate_fusion_weight "$PYTHON" ablate_fusion_weight.py
  step run_crop_check "$PYTHON" run_crop_check.py
}

stage_analysis() {
  step analyze_significance "$PYTHON" analyze_significance.py
  step analyze_inversion "$PYTHON" analyze_inversion.py
  step analyze_per_category "$PYTHON" analyze_per_category.py
  step analyze_localisation "$PYTHON" analyze_localisation.py
  step analyze_divergence "$PYTHON" analyze_divergence.py
  step analyze_mvtec_split "$PYTHON" analyze_mvtec_split.py
  step analyze_mixed_fewshot "$PYTHON" analyze_mixed_fewshot.py
  step analyze_contamination "$PYTHON" analyze_contamination.py
  step analyze_confounders "$PYTHON" analyze_confounders.py
  step analyze_external "$PYTHON" analyze_external.py
  step analyze_morphology "$PYTHON" analyze_morphology.py
  step analyze_seeds "$PYTHON" analyze_seeds.py
  step analyze_bootstrap "$PYTHON" analyze_bootstrap.py
  step analyze_operating_points "$PYTHON" analyze_operating_points.py
  step analyze_sdnet_folds "$PYTHON" analyze_sdnet_folds.py
  step analyze_coreset_budget "$PYTHON" analyze_coreset_budget.py
  step analyze_fusion_weight "$PYTHON" analyze_fusion_weight.py
  step analyze_crop_check "$PYTHON" analyze_crop_check.py
  step make_figures "$PYTHON" make_figures.py
}

run_stage() {
  case "$1" in
    data | benchmark | experiments | analysis)
      "stage_$1" ;;
    all)
      stage_data
      stage_benchmark
      stage_experiments
      stage_analysis ;;
    *)
      echo "unknown stage: $1" >&2
      sed -n '4,11p' "$0" >&2
      exit 2 ;;
  esac
}

if [ "$#" -eq 0 ]; then
  set -- all
fi
# Validate every stage name before running anything (run_stage exits on an unknown one).
for stage in "$@"; do
  case "$stage" in
    data | benchmark | experiments | analysis | all) ;;
    *) run_stage "$stage" ;;
  esac
done

if ! command -v "$PYTHON" >/dev/null || ! "$PYTHON" -c "import torch, transformers" 2>/dev/null; then
  echo "no usable Python ($PYTHON): activate the environment from README.md or set PYTHON" >&2
  exit 1
fi
mkdir -p "$LOG_DIR"
echo "python: $(command -v "$PYTHON") ($("$PYTHON" --version 2>&1)), DEVICE=$DEVICE"

for stage in "$@"; do
  run_stage "$stage"
done
echo "[$(date '+%F %T')] done: $*"
