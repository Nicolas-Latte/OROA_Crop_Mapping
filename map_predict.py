"""Crop map of predict.year, tile by tile, with the best checkpoint of run_name.

Outputs in work_dir/run_name/map/ (uint8, 255 = nodata):
    crop_<year>_pred.tif   0 = non-crop, 1 = crop
    crop_<year>_prob.tif   confidence of the chosen class, 0–100 %
"""
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import torch
from omegaconf import OmegaConf
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.geometry import box
from tqdm import tqdm

from dataset import build_dataset, input_shape
from model import PixelLSTM


def main():
    cfg = OmegaConf.load(Path(__file__).with_name("config.yaml"))
    out_dir = Path(cfg.paths.work_dir) / cfg.run_name
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # model
    model = PixelLSTM(*input_shape(cfg), cfg.model.hidden_dim, cfg.model.n_layers)
    state = torch.load(out_dir / "checkpoints" / "best.ckpt", map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict({k.removeprefix("model.").replace("encoder.rnn.", "rnn."): v   # also reads checkpoints
                           for k, v in state.items() if k.startswith("model.")})           # of the original code
    model.to(device).eval()

    # data
    dataset = build_dataset(cfg, cfg.predict.year)

    # output grid and tiles
    res = dataset.res[0]
    zone = None
    if cfg.predict.zone:
        zone = gpd.read_file(cfg.predict.zone).to_crs(dataset.crs).union_all()
        x0, y0, x1, y1 = zone.bounds
        x0, y0 = math.floor(x0 / res) * res, math.floor(y0 / res) * res
        x1, y1 = math.ceil(x1 / res) * res, math.ceil(y1 / res) * res
    else:
        x0, x1 = dataset.bounds[0].start, dataset.bounds[0].stop
        y0, y1 = dataset.bounds[1].start, dataset.bounds[1].stop
    width, height = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
    transform = from_origin(x0, y1, res, res)

    n = cfg.predict.tile_size
    size = n * res
    tiles = [(x, y) for x in np.arange(x0, x1, size) for y in np.arange(y0, y1, size)
             if zone is None or zone.intersects(box(x, y, x + size, y + size))]
    time = slice(dataset.bounds[2].start, dataset.bounds[2].stop)

    pred = np.full((height, width), 255, dtype=np.uint8)
    prob = np.full((height, width), 255, dtype=np.uint8)
    bs = cfg.predict.batch_size[cfg.data.source]

    with torch.no_grad():
        for start in tqdm(range(0, len(tiles), bs)):
            batch = tiles[start:start + bs]
            samples = [dataset[(slice(x, x + size), slice(y, y + size), time)] for x, y in batch]
            image = torch.stack([s["image"] for s in samples]).to(device)
            valid = torch.stack([s["valid"] for s in samples]).numpy()

            confidence, label = torch.softmax(model(image), dim=1).max(dim=1)
            label = np.where(valid, label.cpu().numpy(), 255).astype(np.uint8)
            confidence = np.where(valid, (confidence * 100).round().cpu().numpy(), 255).astype(np.uint8)

            for i, (x, y) in enumerate(batch):
                row, col = int(round((y1 - (y + size)) / res)), int(round((x - x0) / res))
                r0, r1 = max(row, 0), min(row + n, height)       # border tiles are cropped
                c0, c1 = max(col, 0), min(col + n, width)
                pred[r0:r1, c0:c1] = label[i, r0 - row:r1 - row, c0 - col:c1 - col]
                prob[r0:r1, c0:c1] = confidence[i, r0 - row:r1 - row, c0 - col:c1 - col]

    if zone is not None:                                         # cut to the exact polygon
        outside = rasterize([(zone, 1)], out_shape=(height, width), transform=transform, dtype=np.uint8) == 0
        pred[outside] = prob[outside] = 255

    (out_dir / "map").mkdir(exist_ok=True)
    for name, array in (("pred", pred), ("prob", prob)):
        path = out_dir / "map" / f"crop_{cfg.predict.year}_{name}.tif"
        with rasterio.open(path, "w", driver="GTiff", height=height, width=width, count=1, dtype="uint8",
                           crs=f"EPSG:{cfg.data.crs}", transform=transform, nodata=255,
                           compress="lzw", bigtiff="yes") as dst:
            dst.write(array, 1)
            dst.build_overviews([2, 4, 8, 16, 32, 64], Resampling.nearest)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
