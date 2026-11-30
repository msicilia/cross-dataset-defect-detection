"""DINO-PatchCore on KolektorSDD2 with and without the centre crop
(run_crop_check.py).

Per arm (crop, nocrop) and reference bank (sdnet, mvtec, vision, ksdd2): AUROC
on the KolektorSDD2 test split per seed, with mean and sd (ddof=1) over seeds;
also the mean over the three foreign (benchmark) banks and the gap, own bank
minus foreign mean. With more than one seed, nocrop minus crop is tested per
bank by a paired t-test across seeds, Holm-corrected over the four banks, and
likewise (uncorrected) for the foreign mean and the gap. Also counts the
defective test images whose mask lies wholly outside the crop arm's patch grid
(map_box of the 256 x 256 frame), i.e. whose defect the centre crop removes.

Input:  <raw>/crop_check/<arm>/seed<s>/<src>__ksdd2/result.json
        the KolektorSDD2 test manifest and masks
Output: results/crop_check.json

Usage:
    python analyze_crop_check.py [--raw results/raw] [--out results/crop_check.json]
                                 [--seeds S ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import config as cfg
from analyze_significance import holm, paired_test, sd1, write_json
from run_crop_check import ARMS, SOURCES, TARGET


def result(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"missing result: {path}")
    return json.loads(path.read_text())


def summary(values) -> dict:
    values = [float(v) for v in values]
    return {"per_seed": values, "mean": float(np.mean(values)), "sd": sd1(values)}


def defects_outside_crop(map_box: list[int]) -> dict:
    """Defective test images whose mask, resized to the 256 x 256 frame, has no
    pixel inside map_box = (top, left, size)."""
    root = Path(cfg.DATASET_PATHS[TARGET])
    records = [r for r in json.loads((root / "manifest_test.json").read_text()) if r["label"]]
    top, left, size = map_box
    outside = 0
    for r in records:
        mask = np.array(Image.open(root / r["mask"]).convert("L")
                        .resize((256, 256), Image.NEAREST)) > 0
        outside += not mask[top:top + size, left:left + size].any()
    return {"defective": len(records), "outside": outside, "map_box": list(map_box)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=cfg.RESULTS_DIR / "raw")
    ap.add_argument("--out", type=Path, default=cfg.RESULTS_DIR / "crop_check.json")
    ap.add_argument("--seeds", nargs="+", type=int, default=cfg.SEEDS)
    args = ap.parse_args()
    seeds = args.seeds
    foreign_banks = [s for s in cfg.DATASETS if s != TARGET]

    out = {"seeds": seeds, "target": TARGET, "sources": SOURCES,
           "foreign_banks": foreign_banks, "arms": {}}
    print(f"{'arm':8s} " + " ".join(f"{s:>8s}" for s in SOURCES)
          + f" {'foreign':>8s} {'gap':>8s}")
    for arm in ARMS:
        root = args.raw / "crop_check" / arm
        rows = {s: [result(root / f"seed{seed}" / f"{s}__{TARGET}" / "result.json")
                    for seed in seeds] for s in SOURCES}
        by_bank = {s: [r["image_auroc"] for r in rows[s]] for s in SOURCES}
        foreign = np.mean([by_bank[s] for s in foreign_banks], axis=0)
        gap = np.array(by_bank[TARGET]) - foreign
        first = rows[SOURCES[0]][0]
        out["arms"][arm] = {
            "processor": first["config"]["processor"],
            "patches_per_image": first.get("patches_per_image"),
            "map_box": first.get("map_box"),
            "by_bank": {s: summary(v) for s, v in by_bank.items()},
            "foreign_mean": summary(foreign), "gap": summary(gap),
        }
        print(f"{arm:8s} " + " ".join(f"{np.mean(by_bank[s]):8.4f}" for s in SOURCES)
              + f" {foreign.mean():8.4f} {gap.mean():8.4f}")

    if len(seeds) > 1:
        a, b = out["arms"]["nocrop"], out["arms"]["crop"]
        by_bank = {s: paired_test(a["by_bank"][s]["per_seed"], b["by_bank"][s]["per_seed"])
                   for s in SOURCES}
        holm(by_bank)
        out["nocrop_minus_crop"] = {
            "by_bank": by_bank,
            "foreign_mean": paired_test(a["foreign_mean"]["per_seed"],
                                        b["foreign_mean"]["per_seed"]),
            "gap": paired_test(a["gap"]["per_seed"], b["gap"]["per_seed"]),
        }
        print(f"\n  paired t-tests: nocrop - crop (df={len(seeds) - 1}; Holm over the "
              f"{len(SOURCES)} banks)")
        for s, r in by_bank.items():
            print(f"    bank {s:8s} diff={r['mean_diff']:+.4f} t={r['t']:+.2f} "
                  f"p={r['p']:.4f} p_holm={r['p_holm']:.4f}")
        for k in ("foreign_mean", "gap"):
            r = out["nocrop_minus_crop"][k]
            print(f"    {k:13s} diff={r['mean_diff']:+.4f} t={r['t']:+.2f} p={r['p']:.4f}")
    else:
        print("\n  one seed: paired tests skipped")

    out["defects_outside_crop"] = defects_outside_crop(out["arms"]["crop"]["map_box"])
    d = out["defects_outside_crop"]
    print(f"\n  defects removed by the crop: {d['outside']} of {d['defective']}")

    write_json(args.out, out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
