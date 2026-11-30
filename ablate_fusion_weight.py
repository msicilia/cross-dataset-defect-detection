"""Sensitivity of WinCLIP+ to the fusion weight of its two terms.

WinCLIP+ scores each of the 14 windows of an image with

    w * language score + (1 - w) * min(distance to nearest reference window / 2, 1)

and takes the maximum over windows (methods/winclip.py); the paper's WinCLIP+
is w = 0.5 and WinCLIP (zero-shot) is w = 1. This script sweeps
w in WEIGHTS for every (source bank, target, seed) of the four datasets
(cfg.ALL_DATASETS), reusing the stored window embeddings:

  * the window embeddings of each dataset's full test split are computed once
    and cached under <results-root>/fusion_weight/cache/<dataset>_test_windows.npy
    (with the paths and labels in <dataset>_test_meta.npz);
  * the reference window embeddings of each (source, seed) are computed once
    by WinCLIP.fit itself, so the reference images are the ones the main run
    drew (up to 500 with the run seed), and cached as
    <source>_seed<s>_reference_windows.npy.

The language and reference terms are then evaluated per window exactly as
WinCLIP.score does, in the same chunks of batch_size images and on the same
devices, so w = 0.5 reproduces the stored winclip_plus scores bit for bit and
w = 1 the stored winclip scores (--smoke checks both against fresh WinCLIP
instances). One cell is written per (w, source, target, seed).

Results: <results-root>/fusion_weight/w<w>/seed<s>/<source>__<target>/
         (default results root: results/raw)

Usage:
    python ablate_fusion_weight.py [--seeds S ...] [--device cuda|mps|cpu]
                                   [--results-root DIR] [--smoke]
"""
from __future__ import annotations

import argparse
import contextlib
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

import config as cfg
from common import build_dataset, cell_done, pick_device, random_subset, save_cell
from evaluate import image_level_metrics
from run_experiments import build_method, method_params

WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]
DATASETS = cfg.ALL_DATASETS
SMOKE_N_REF = 8
SMOKE_N_TEST = 8


def w_dir(w: float) -> str:
    return f"w{float(w)}"


def cell_config(w: float, source: str, target: str, seed: int, n_reference: int,
                smoke: bool) -> dict:
    config = {"experiment": "fusion_weight", "method": "winclip_fusion",
              "fusion_weight": float(w), "source": source, "target": target, "seed": seed,
              **method_params("winclip_plus"), "n_reference": n_reference}
    if smoke:
        config["smoke"] = {"n_reference": SMOKE_N_REF, "n_test": SMOKE_N_TEST}
    return config


def smoke_test_split(split, n: int):
    """n // 2 normal and n // 2 defective test images, in split order."""
    normal = [p for p, y in zip(split.image_paths, split.labels) if y == 0][: n // 2]
    defective = [p for p, y in zip(split.image_paths, split.labels) if y == 1][: n // 2]
    return normal + defective, np.array([0] * len(normal) + [1] * len(defective))


# ── caches ────────────────────────────────────────────────────────────────────

def _atomic_save(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)


class WindowCache:
    """Window embeddings of test splits and reference banks, computed once."""

    def __init__(self, model, cache_dir: Path, smoke: bool):
        self.model = model
        self.dir = cache_dir
        self.smoke = smoke
        self._tests = {}

    def test(self, name: str):
        """(features (N * W, D) float32, paths, labels, W) of a test split."""
        if name in self._tests:
            return self._tests[name]
        split = build_dataset(name).test()
        if self.smoke:
            paths, labels = smoke_test_split(split, SMOKE_N_TEST)
        else:
            paths, labels = list(split.image_paths), np.array(split.labels)
        feats_path = self.dir / f"{name}_test_windows.npy"
        meta_path = self.dir / f"{name}_test_meta.npz"
        if feats_path.exists() and meta_path.exists():
            meta = np.load(meta_path, allow_pickle=False)
            if (list(meta["paths"]) != [str(p) for p in paths]
                    or int(meta["batch_size"]) != self.model.batch_size):
                raise RuntimeError(f"{feats_path} was computed for other images or batch "
                                   f"size; move the cache aside to recompute it")
            feats = np.load(feats_path, mmap_mode="r")
            n_win = int(meta["n_windows"])
        else:
            print(f"  encoding {len(paths)} test images of {name}")
            feats, n_win = self.model._window_features(paths, desc=f"windows [{name}]")
            _atomic_save(feats_path, lambda f: np.save(f, feats))
            _atomic_save(meta_path, lambda f: np.savez(
                f, paths=np.array([str(p) for p in paths]), labels=np.asarray(labels),
                n_windows=n_win, batch_size=self.model.batch_size))
        assert feats.shape[0] == len(paths) * n_win, feats.shape
        self._tests[name] = (feats, paths, np.asarray(labels), n_win)
        return self._tests[name]

    def reference(self, source: str, seed: int) -> tuple[np.ndarray, int]:
        """(reference windows (R * W, D), number of reference images) for a bank."""
        references = build_dataset(source).normal_train().image_paths
        if self.smoke:
            references = random_subset(references, SMOKE_N_REF, np.random.default_rng(seed))
        n_reference = min(len(references), self.model.max_train_images)
        path = self.dir / f"{source}_seed{seed}_reference_windows.npy"
        if path.exists():
            return np.load(path), n_reference
        # fit() draws the reference images exactly as the main run does.
        self.model.fit(references, seed=seed)
        ref = self.model.reference
        _atomic_save(path, lambda f: np.save(f, ref))
        return ref, n_reference


# ── per-window terms, as in WinCLIP.score ────────────────────────────────────

@torch.no_grad()
def window_terms(model, feats, n_images: int, n_win: int, ref: torch.Tensor | None):
    """(language score, reference distance) per window, (N, W) CPU tensors,
    computed chunk by chunk exactly as WinCLIP.score does (ref None: no distance)."""
    lang_rows, dist_rows = [], []
    bs = model.batch_size
    for i in range(0, n_images, bs):
        n = min(bs, n_images - i)
        f = np.ascontiguousarray(feats[i * n_win:(i + n) * n_win])
        t = torch.tensor(f).to(model.device)
        if ref is None:
            sp = t @ model._pos.T
            sn = t @ model._neg.T
            lang = torch.softmax(torch.stack([sp, sn], -1) * model.temperature,
                                 -1)[..., 0].max(-1).values
            lang_rows.append(lang.reshape(n, n_win).cpu())
        else:
            dist_rows.append(torch.cdist(t.cpu(), ref).min(dim=1).values.reshape(n, n_win))
    return (torch.cat(lang_rows) if lang_rows else None,
            torch.cat(dist_rows) if dist_rows else None)


def fused_scores(lang: torch.Tensor, dist: torch.Tensor, w: float) -> np.ndarray:
    s = w * lang + (1 - w) * (dist / 2.0).clamp(0, 1)
    return s.max(dim=1).values.numpy()


# ── driver ────────────────────────────────────────────────────────────────────

def run(seeds: list[int], device: str, results_root: Path, smoke: bool) -> None:
    root = results_root / "fusion_weight"
    print(f"device={device} seeds={seeds} weights={WEIGHTS} results_root={results_root} "
          f"smoke={smoke}")
    model = build_method("winclip_plus", device)
    if model._pos is None:
        model._encode_prompts()    # as fit() and score() do on first use
    cache = WindowCache(model, root / "cache", smoke)
    languages = {}

    def language(tgt):
        if tgt not in languages:
            feats, paths, _, n_win = cache.test(tgt)
            languages[tgt], _ = window_terms(model, feats, len(paths), n_win, None)
        return languages[tgt]

    for seed in seeds:
        for src in DATASETS:
            n_reference = SMOKE_N_REF if smoke else min(
                len(build_dataset(src).normal_train().image_paths), model.max_train_images)
            pending = {}
            for tgt in DATASETS:
                for w in WEIGHTS:
                    out_dir = root / w_dir(w) / f"seed{seed}" / f"{src}__{tgt}"
                    config = cell_config(w, src, tgt, seed, n_reference, smoke)
                    if not cell_done(out_dir, config):
                        pending.setdefault(tgt, []).append((w, out_dir, config))
            if not pending:
                print(f"  [{src}, seed {seed}] all cells done")
                continue

            print(f"\n[seed {seed}] source bank {src}")
            ref, n_ref = cache.reference(src, seed)
            assert n_ref == n_reference, (n_ref, n_reference)
            ref_t = torch.tensor(ref)
            for tgt, cells in pending.items():
                feats, paths, labels, n_win = cache.test(tgt)
                lang = language(tgt)
                _, dist = window_terms(model, feats, len(paths), n_win, ref_t)
                for w, out_dir, config in cells:
                    scores = fused_scores(lang, dist, w)
                    metrics = image_level_metrics(scores, labels)
                    save_cell(out_dir, config,
                              {"image_auroc": metrics.image_auroc,
                               "image_ap": metrics.image_ap,
                               "n_reference_windows": int(ref.shape[0]),
                               "n_windows": int(n_win)},
                              device, scores=scores, labels=labels, paths=paths)
                    print(f"    w={w:<4} {src} -> {tgt}: AUROC={metrics.image_auroc:.4f}")

    if smoke:
        verify(device, root, seeds[0])


def verify(device: str, root: Path, seed: int) -> None:
    """--smoke: the stored w = 0.5 and w = 1 cells of the sdnet bank must equal the
    scores of fresh WinCLIP+ and WinCLIP instances on the same images."""
    src = DATASETS[0]
    references = random_subset(build_dataset(src).normal_train().image_paths, SMOKE_N_REF,
                               np.random.default_rng(seed))
    checks = {0.5: build_method("winclip_plus", device), 1.0: build_method("winclip", device)}
    ok = True
    for w, instance in checks.items():
        instance.fit(references, seed=seed)
        for tgt in DATASETS:
            z = np.load(root / w_dir(w) / f"seed{seed}" / f"{src}__{tgt}" / "scores.npz",
                        allow_pickle=False)
            paths = [Path(p) for p in z["paths"]]
            direct = np.asarray(instance.score(paths), dtype=np.float64)
            same = np.array_equal(direct, z["scores"])
            ok &= same
            print(f"  verify w={w} ({instance.name}) {src} -> {tgt}: "
                  f"bit-for-bit {'equal' if same else 'DIFFERENT'} "
                  f"(max |diff| {np.abs(direct - z['scores']).max():.3g})")
    if not ok:
        raise SystemExit("fusion-weight scores differ from WinCLIP.score")
    print("  verification passed")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seeds", nargs="+", type=int, default=cfg.SEEDS)
    p.add_argument("--device", default=None,
                   help="default: $DEVICE, else cuda, mps, cpu")
    p.add_argument("--results-root", type=Path, default=cfg.RESULTS_DIR / "raw",
                   help="directory that receives fusion_weight/ (default: results/raw)")
    p.add_argument("--smoke", action="store_true",
                   help=f"{SMOKE_N_REF} reference and {SMOKE_N_TEST} test images per "
                        f"dataset, seed 0 only unless --seeds is given, then a "
                        f"bit-for-bit check against WinCLIP.score")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    seeds = args.seeds
    if args.smoke and seeds == cfg.SEEDS:
        seeds = [0]
    run(seeds, pick_device(args.device), args.results_root, args.smoke)
