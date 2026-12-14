"""Spatial cells, folds and DataLoaders.

The study area is cut into patch-sized cells, shuffled once and dealt into n_folds.
One fold validates, the others train. Splitting by cell keeps the pixels of a patch
on the same side; shuffling spreads every fold over the whole area. Neighbouring
train and validation cells touch, so this measures mapping ability inside the region,
not transfer to another one.
"""
import random
from pathlib import Path

import geopandas as gpd
import numpy as np
import torch
from shapely.geometry import box
from torch.utils.data import DataLoader
from torchgeo.samplers import GeoSampler


def load_folds(cfg, dataset):
    """{fold: [(x, y), ...]} read from cell_grid.gpkg, which is created if absent."""
    path = Path(cfg.paths.cell_grid)
    if not path.exists():
        area = gpd.read_file(cfg.paths.study_area).to_crs(dataset.crs).union_all()
        size = cfg.data.patch_size * dataset.res[0]
        cells = [(x, y, box(x, y, x + size, y + size))
                 for x in np.arange(dataset.bounds[0].start, dataset.bounds[0].stop, size)
                 for y in np.arange(dataset.bounds[1].start, dataset.bounds[1].stop, size)]
        cells = [c for c in cells if area.contains(c[2])]       # fully inside the study area
        random.shuffle(cells)
        gpd.GeoDataFrame({"x": [c[0] for c in cells], "y": [c[1] for c in cells],
                          "fold": [i % cfg.split.n_folds for i in range(len(cells))]},
                         geometry=[c[2] for c in cells], crs=dataset.crs).to_file(path, driver="GPKG")

    grid = gpd.read_file(path)
    # grid["x"], not grid.x: GeoPandas uses .x / .y for point geometries
    return {k: list(zip(grid.loc[grid["fold"] == k, "x"], grid.loc[grid["fold"] == k, "y"]))
            for k in range(cfg.split.n_folds)}


class CellSampler(GeoSampler):
    """One query per cell; random order at every epoch if shuffle=True."""

    def __init__(self, dataset, cells, size, shuffle):
        super().__init__(dataset)
        self.cells, self.size, self.shuffle = cells, size, shuffle
        self.time = slice(dataset.bounds[2].start, dataset.bounds[2].stop)

    def __len__(self):
        return len(self.cells)

    def __iter__(self):
        order = np.random.permutation(len(self.cells)) if self.shuffle else range(len(self.cells))
        for i in order:
            x, y = self.cells[i]
            yield slice(x, x + self.size), slice(y, y + self.size), self.time


def collate(samples):
    return {key: torch.stack([s[key] for s in samples]) for key in ("image", "mask")}


def build_loaders(cfg, dataset):
    folds = load_folds(cfg, dataset)
    val_cells = folds[cfg.split.val_fold]
    train_cells = [c for k, cells in folds.items() if k != cfg.split.val_fold for c in cells]
    print(f"cells: {len(train_cells)} training, {len(val_cells)} validation (fold {cfg.split.val_fold})")

    size = cfg.data.patch_size * dataset.res[0]

    def loader(cells, shuffle):
        return DataLoader(dataset, sampler=CellSampler(dataset, cells, size, shuffle), collate_fn=collate,
                          batch_size=cfg.training[cfg.data.source].batch_size,
                          num_workers=cfg.training.num_workers)

    return loader(train_cells, shuffle=True), loader(val_cells, shuffle=False)
