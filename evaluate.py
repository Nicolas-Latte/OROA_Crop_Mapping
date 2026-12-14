"""The validation metrics of training, computed from the map of predict.year.

Same pixels (cells of the validation fold) and same formulas as in training.
    predict.year = 2024 (label_year) : values should match val_* at the epoch of best.ckpt
    predict.year = 2025              : same places, a year the model never saw
"""
from pathlib import Path

import geopandas as gpd
import rasterio
import torch
from omegaconf import OmegaConf
from rasterio.features import rasterize
from torchmetrics.classification import MulticlassStatScores

from lightning_module import scores


def main():
    cfg = OmegaConf.load(Path(__file__).with_name("config.yaml"))
    year = cfg.predict.year
    with rasterio.open(Path(cfg.paths.work_dir) / cfg.run_name / "map" / f"crop_{year}_pred.tif") as src:
        pred, transform, crs = src.read(1), src.transform, src.crs

    def burn(polygons):
        """True inside the polygons, on the grid of the map."""
        return rasterize(polygons.to_crs(crs), out_shape=pred.shape, transform=transform) == 1

    labels = gpd.read_file(Path(cfg.paths.masks_dir) / f"champs_{year}_0&1.gpkg")
    grid = gpd.read_file(cfg.paths.cell_grid)
    cells = grid[grid["fold"] == cfg.split.val_fold]
    crop = burn(labels[labels["label"] == 1].geometry)          # everything else is non-crop
    keep = burn(cells.geometry) & (pred != 255)

    # far fewer pixels than expected = predict.zone does not cover all validation cells
    print(f"{keep.sum()} pixels evaluated, {len(cells) * cfg.data.patch_size ** 2} in the validation cells")

    stats = MulticlassStatScores(num_classes=2, average=None)(
        torch.from_numpy(pred[keep]).long(), torch.from_numpy(crop[keep]).long())
    for name, value in scores(stats, "val_").items():
        print(f"{name:20s}{value:.4f}")


if __name__ == "__main__":
    main()
