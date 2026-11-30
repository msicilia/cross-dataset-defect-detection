"""Morphology versus material as the axis of cross-domain transfer.

Reads the cells of run_morphology.py. Per detector and seed, for each
partition P of run_morphology.PARTITIONS (two clusters of three groups):

  within(P)    mean AUROC over ordered (source, target) pairs, source != target,
               in the same cluster (12 pairs)
  cross(P)     mean AUROC over pairs in different clusters (18 pairs)
  contrast(P)  within(P) - cross(P): how well P separates good from poor transfer

The two partitions share sdnet-mvtec_tex and mvtec_metal-vision as within-
cluster pairs; they differ on where ksdd2 (flat, metallic) and mvtec_nonmetal
(objects, non-metallic) belong. contrast(morphology) - contrast(material) is
tested per detector with a paired t-test across seeds (two-sided, df =
n_seeds - 1), Holm-adjusted over the detectors, and on the per-seed mean over
detectors.

Affinity of the two discriminating groups g (ksdd2, mvtec_nonmetal): mean
AUROC over both directions between g and the other members of its morphology
cluster, and of its material cluster.

Partition ranking: the contrast of every balanced two-way partition of the six
groups (ten partitions of three against three), per detector and pooled, with
the rank of the morphology partition among them. This asks, without any
distributional assumption, whether any other way of pairing the six groups
separates good from poor transfer better than morphology does.

Usage:  python analyze_morphology.py
Output: results/morphology.json
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations

import numpy as np

import config as cfg
from analyze_significance import holm, paired_test, sd1, write_json
from run_morphology import GROUPS, METHODS, PARTITIONS

RAW = cfg.RESULTS_DIR / "raw"
DISCRIMINATING = ["ksdd2", "mvtec_nonmetal"]


def auroc(method: str, src: str, tgt: str, seed: int) -> float:
    path = RAW / f"{method}_morphology" / f"{src}__{tgt}" / f"seed{seed}" / "result.json"
    if not path.exists():
        raise SystemExit(f"missing run {path}; run run_morphology.py first")
    return float(json.loads(path.read_text())["image_auroc"])


def balanced_partitions(groups: list[str]) -> dict[str, list[list[str]]]:
    """Every split of `groups` into two clusters of equal size, keyed by the
    cluster that holds the first group (so each partition appears once)."""
    first, rest = groups[0], groups[1:]
    half = len(groups) // 2
    out = {}
    for mates in combinations(rest, half - 1):
        a = [first, *mates]
        b = [g for g in groups if g not in a]
        out["+".join(a) + " | " + "+".join(b)] = [a, b]
    return out


ALL_PARTITIONS = {**PARTITIONS, **balanced_partitions(GROUPS)}


def cluster_of(partition: str, group: str) -> list[str]:
    return next(c for c in ALL_PARTITIONS[partition] if group in c)


def contrast(A: dict, partition: str, seed_index: int) -> tuple[float, float]:
    within, cross = [], []
    for s in GROUPS:
        for t in GROUPS:
            if s == t:
                continue
            same = t in cluster_of(partition, s)
            (within if same else cross).append(A[s, t][seed_index])
    return float(np.mean(within)), float(np.mean(cross))


def partition_ranking(A: dict, n_seeds: int) -> dict:
    """Mean contrast of every balanced partition, best first, and where the
    named partitions fall."""
    rows = []
    for name, clusters in balanced_partitions(GROUPS).items():
        per_seed = [w - c for w, c in (contrast(A, name, i) for i in range(n_seeds))]
        rows.append({"partition": name, "clusters": clusters, **summary(per_seed)})
    rows.sort(key=lambda r: -r["mean"])
    named = {}
    for p, clusters in PARTITIONS.items():
        key = next(r["partition"] for r in rows
                   if sorted(map(sorted, r["clusters"])) == sorted(map(sorted, clusters)))
        named[p] = {"partition": key, "rank": 1 + next(i for i, r in enumerate(rows)
                                                        if r["partition"] == key)}
    return {"n_partitions": len(rows), "ranked": rows, "named": named}


def summary(values) -> dict:
    values = [float(v) for v in values]
    return {"per_seed": values, "mean": float(np.mean(values)), "sd": sd1(values)}


def analyse(method: str, seeds: list[int]) -> dict:
    A = {(s, t): [auroc(method, s, t, seed) for seed in seeds] for s in GROUPS for t in GROUPS}
    out = {"matrix": {f"{s}__{t}": summary(A[s, t]) for s in GROUPS for t in GROUPS},
           "partitions": {}, "affinity": {}}
    for p in PARTITIONS:
        wc = [contrast(A, p, i) for i in range(len(seeds))]
        out["partitions"][p] = {"within": summary([w for w, _ in wc]),
                                "cross": summary([c for _, c in wc]),
                                "contrast": summary([w - c for w, c in wc])}
    out["morphology_minus_material"] = paired_test(
        out["partitions"]["morphology"]["contrast"]["per_seed"],
        out["partitions"]["material"]["contrast"]["per_seed"])
    for g in DISCRIMINATING:
        out["affinity"][g] = {}
        for p in PARTITIONS:
            mates = [h for h in cluster_of(p, g) if h != g]
            vals = [np.mean([A[g, h][i] for h in mates] + [A[h, g][i] for h in mates])
                    for i in range(len(seeds))]
            out["affinity"][g][p] = {"with": mates, **summary(vals)}
    out["partition_ranking"] = partition_ranking(A, len(seeds))
    out["_A"] = A   # per-seed matrix, used for the pooled ranking; dropped before writing
    return out


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    seeds = list(cfg.SEEDS)
    methods = {m: analyse(m, seeds) for m in METHODS}
    tests = {m: r["morphology_minus_material"] for m, r in methods.items()}
    holm(tests)
    pooled = {p: [float(np.mean([methods[m]["partitions"][p]["contrast"]["per_seed"][i]
                                 for m in METHODS])) for i in range(len(seeds))]
              for p in PARTITIONS}
    # Pooled ranking: the matrix averaged over detectors, per seed.
    A_pooled = {k: [float(np.mean([methods[m]["_A"][k][i] for m in METHODS]))
                    for i in range(len(seeds))]
                for k in methods[METHODS[0]]["_A"]}
    for m in METHODS:
        del methods[m]["_A"]
    payload = {"seeds": seeds, "groups": GROUPS, "partitions": PARTITIONS,
               "methods": methods,
               "pooled": {"contrast": {p: summary(v) for p, v in pooled.items()},
                          "morphology_minus_material": paired_test(pooled["morphology"],
                                                                   pooled["material"]),
                          "partition_ranking": partition_ranking(A_pooled, len(seeds))}}
    path = cfg.RESULTS_DIR / "morphology.json"
    write_json(path, payload)

    print("contrast = within-cluster minus cross-cluster AUROC (mean ± sd over seeds)")
    for m, r in methods.items():
        c = r["partitions"]
        t = r["morphology_minus_material"]
        print(f"  {m:20s} morphology {c['morphology']['contrast']['mean']:+.3f}"
              f"  material {c['material']['contrast']['mean']:+.3f}"
              f"  diff {t['mean_diff']:+.3f}  t={t['t']:.2f}  p_holm={t['p_holm']:.2g}")
        for g, a in r["affinity"].items():
            print(f"      {g:15s} with morphology mates {a['morphology']['mean']:.3f}"
                  f"  with material mates {a['material']['mean']:.3f}")
    pt = payload["pooled"]["morphology_minus_material"]
    print(f"  pooled: diff {pt['mean_diff']:+.3f}  t={pt['t']:.2f}  p={pt['p']:.2g}")
    print("rank of the morphology partition among the 10 balanced partitions "
          "(1 = largest contrast):")
    for m, r in methods.items():
        rk = r["partition_ranking"]
        print(f"  {m:20s} morphology rank {rk['named']['morphology']['rank']}, "
              f"material rank {rk['named']['material']['rank']}; "
              f"best: {rk['ranked'][0]['partition']} ({rk['ranked'][0]['mean']:+.3f})")
    rk = payload["pooled"]["partition_ranking"]
    print(f"  {'pooled':20s} morphology rank {rk['named']['morphology']['rank']}, "
          f"material rank {rk['named']['material']['rank']}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
