# Split manifests

The exact splits used for every result in the paper. `reproduce.sh data`
(`preprocess.py --sdnet-folds 5`) regenerates them byte-for-byte from the
dataset releases; the hashes below let a reader check that it did. Each manifest
is a JSON list of records `{"path": <relative to the dataset root>, "label":
0 | 1, "mask": <path or null>}` (MVTec AD records also carry `"category"`).

| File | Images | Defective | SHA-256 (first 16 hex) |
|---|---:|---:|---|
| `sdnet2018/manifest_train.json` | 37,713 | 0 | `b66bf5bc1c044349` |
| `sdnet2018/manifest_test.json` | 11,466 | 1,571 | `f47b8afbc1d1fd3a` |
| `sdnet2018_folds/fold0/manifest_train.json` | 38,526 | 0 | `84e18c3c2599d90b` |
| `sdnet2018_folds/fold0/manifest_test.json` | 10,720 | 1,638 | `cbc084e10559568d` |
| `sdnet2018_folds/fold1/manifest_train.json` | 38,065 | 0 | `04ea906bc5fc953a` |
| `sdnet2018_folds/fold1/manifest_test.json` | 11,214 | 1,671 | `b1ce4f12ec8d7044` |
| `sdnet2018_folds/fold2/manifest_train.json` | 37,857 | 0 | `2dd82798bf4703a4` |
| `sdnet2018_folds/fold2/manifest_test.json` | 11,474 | 1,723 | `b2f3e0d6d61e8425` |
| `sdnet2018_folds/fold3/manifest_train.json` | 38,271 | 0 | `5489012df9a6a4da` |
| `sdnet2018_folds/fold3/manifest_test.json` | 11,218 | 1,881 | `b4ce1e13e544f741` |
| `sdnet2018_folds/fold4/manifest_train.json` | 37,713 | 0 | `b66bf5bc1c044349` |
| `sdnet2018_folds/fold4/manifest_test.json` | 11,466 | 1,571 | `fef65f0eaffd0010` |
| `mvtec_anomaly_detection/manifest_train.json` | 1,281 | 0 | `e31474fddc6a19f3` |
| `mvtec_anomaly_detection/manifest_test.json` | 549 | 413 | `56bab4b68fab9344` |
| `mvtec_anomaly_detection/manifest_all_train.json` | 3,629 | 0 | `2f86d394a5d2cb8a` |
| `mvtec_anomaly_detection/manifest_all_test.json` | 1,725 | 1,258 | `36fc11034ced01fb` |
| `vision_dataset/manifest_train.json` | 4,125 | 0 | `c21d5d08632c2f21` |
| `vision_dataset/manifest_test.json` | 1,628 | 595 | `20e1bb0cbe8dbb9a` |
| `kolektorsdd2/manifest_train.json` | 2,085 | 0 | `979797effed8b4f9` |
| `kolektorsdd2/manifest_test.json` | 1,004 | 110 | `de28a8ecebae4a91` |

How each split is drawn (`preprocess.py`, seed 0 throughout):

- **SDNET2018**: by photograph. Within each subset (walls, decks, pavements)
  80% of the photographs supply the reference pool (their uncracked patches)
  and 20% the test split (all their patches). The five folds cut the same
  shuffled order into fifths; fold 4 is the main split (identical train
  manifest, test manifest in a different record order).
- **MVTec AD**: the official split; `manifest_*.json` hold the five benchmark
  categories (metal_nut, screw, tile, wood, grid), `manifest_all_*.json` all
  fifteen (morphology experiment).
- **VISION**: Casting, Ring, Screw and Cylinder; per category, 80% of the
  unannotated `inference` images form the reference pool and 20% the normal
  test images; the defective test images are all of `train` and `val`.
- **KolektorSDD2**: the official split; the 246 defective training images are
  unused.

`stats.json` next to each manifest records the counts and image statistics.
