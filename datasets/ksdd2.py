"""KolektorSDD2 loader.

Reads manifest_train.json / manifest_test.json written by preprocess.py. The
split is the official one: reference images are the defect-free images of
train/, the test split is all of test/. Labels come from the ground-truth
masks (a non-empty <image>_GT.png marks a defective image).

Directory layout:
    <root>/train/<id>.png, <root>/train/<id>_GT.png
    <root>/test/<id>.png,  <root>/test/<id>_GT.png

Reference:
    Božič, Tabernik and Skočaj, Mixed supervision for surface-defect detection:
    from weakly to fully supervised learning, Computers in Industry, 2021.
    https://www.vicos.si/resources/kolektorsdd2/
"""
from __future__ import annotations

from pathlib import Path

from .base import DatasetSplit, DefectDataset, read_manifest


class KSDD2Dataset(DefectDataset):
    name = "ksdd2"

    def __init__(self, root: Path):
        self.root = Path(root)

    def _from_manifest(self, name: str) -> DatasetSplit:
        records = read_manifest(self.root, name)
        imgs = [self.root / r["path"] for r in records]
        labels = [r["label"] for r in records]
        masks = [(self.root / r["mask"] if r.get("mask") else None) for r in records]
        return DatasetSplit(imgs, labels, masks)

    def normal_train(self) -> DatasetSplit:
        return self._from_manifest("train")

    def test(self) -> DatasetSplit:
        return self._from_manifest("test")
