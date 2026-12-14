"""The two inputs, both returned as  image (T*C, H, W)  + optional  mask (label).

    embeddings : T = years,  C = 64 AlphaEarth bands
    s2         : T = months, C = 10 standardised Sentinel-2 bands

A sample is requested with a spatial query (x_slice, y_slice, t_slice), as in TorchGeo.
"""
from pathlib import Path

import numpy as np
import rasterio
import torch
from pyproj import CRS
from rasterio.windows import Window
from torchgeo.datasets import GeoDataset, RasterDataset, VectorDataset


class YearRaster(RasterDataset):
    filename_glob = "*.tif"
    is_image = True


def fill_nodata(sample):
    sample["image"] = torch.nan_to_num(sample["image"].float(), nan=0.0)
    return sample


class LabelMask(VectorDataset):
    """Rasterised label polygons; a patch without any polygon is all non-crop (0)."""

    def __getitem__(self, query):
        try:
            return super().__getitem__(query)
        except IndexError:
            res = self.res[0] if hasattr(self.res, "__len__") else self.res
            h = max(1, round((query[1].stop - query[1].start) / res))
            w = max(1, round((query[0].stop - query[0].start) / res))
            return {"mask": torch.zeros(h, w, dtype=torch.long)}


# ── embeddings ────────────────────────────────────────────────────────────────

class EmbeddingSeries(GeoDataset):
    """One raster mosaic per year, stacked along the channels (oldest first)."""

    def __init__(self, cfg, end_year):
        super().__init__()
        self.transforms = None
        self.labels = None
        self.years = [
            YearRaster(paths=str(Path(cfg.paths.embeddings_dir) / str(y)),
                       crs=CRS.from_epsg(cfg.data.crs), transforms=fill_nodata)
            for y in range(end_year - cfg.data.n_years + 1, end_year + 1)
        ]
        self.index = self.years[0].index      # all years share the same grid
        self.res = self.years[0].res

    def __getitem__(self, query):
        sample = {"image": torch.cat([year[query]["image"] for year in self.years])}
        sample["valid"] = (sample["image"] != 0).any(dim=0)      # False = no embedding here
        if self.labels is not None:
            sample["mask"] = self.labels[query]["mask"]
        return sample


# ── Sentinel-2 ────────────────────────────────────────────────────────────────

def s2_months(cfg, end_year):
    """(year, month) of every time step. The last year stops earlier (final_month)."""
    s2 = cfg.s2
    return [(y, m)
            for y in range(end_year - cfg.data.n_years + 1, end_year + 1)
            for m in range(s2.first_month, (s2.final_month if y == end_year else s2.last_month) + 1)]


class S2Series(GeoDataset):
    """Monthly Sentinel-2 composites: one file per spectral band, one raster band per month."""

    def __init__(self, cfg, end_year):
        super().__init__()
        self.transforms = None
        self.labels = None
        self.nodata = cfg.s2.nodata
        self.files_ = []
        for band in cfg.s2.bands:
            found = list(Path(cfg.paths.s2_dir).glob(cfg.s2.file_glob.format(band=band)))
            assert len(found) == 1, f"expected one file for band {band}, found {len(found)}"
            self.files_.append(found[0])

        with rasterio.open(self.files_[0]) as src:
            self.affine, self.size = src.transform, (src.height, src.width)
            months = [str(d)[:6] for d in src.descriptions]     # band description = "YYYYMMDD"
            assert src.crs.to_epsg() == cfg.data.crs, "reproject the Sentinel-2 files first"
        # raster band (1-based) of each time step
        self.band_idx = [months.index(f"{y}{m:02d}") + 1 for y, m in s2_months(cfg, end_year)]

        ref = YearRaster(paths=str(self.files_[0]), crs=CRS.from_epsg(cfg.data.crs))
        self.index, self.res = ref.index, ref.res
        self.mean = np.array(list(cfg.s2.mean), dtype=np.float32)
        self.std = np.array(list(cfg.s2.std), dtype=np.float32)
        self._open = None                                       # file handles, opened on first use

    def __getstate__(self):                                     # handles cannot go to DataLoader workers
        return {**self.__dict__, "_open": None}

    def read(self, query):
        """Raw values (bands, months, h, w); nodata outside the raster."""
        res = self.affine.a
        col = int(round((query[0].start - self.affine.c) / res))
        row = int(round((self.affine.f - query[1].stop) / res))
        w = int(round((query[0].stop - query[0].start) / res))
        h = int(round((query[1].stop - query[1].start) / res))

        out = np.full((len(self.files_), len(self.band_idx), h, w), self.nodata, dtype=np.int16)
        r0, r1 = max(row, 0), min(row + h, self.size[0])
        c0, c1 = max(col, 0), min(col + w, self.size[1])
        if r1 > r0 and c1 > c0:
            self._open = self._open or [rasterio.open(f) for f in self.files_]
            for b, src in enumerate(self._open):
                out[b, :, r0 - row:r1 - row, c0 - col:c1 - col] = src.read(
                    self.band_idx, window=Window(c0, r0, c1 - c0, r1 - r0))
        return out

    def __getitem__(self, query):
        raw = self.read(query)
        valid = raw != self.nodata
        z = (raw.astype(np.float32) - self.mean[:, None, None, None]) / self.std[:, None, None, None]
        z[~valid] = 0.0                                         # missing value = band mean
        image = np.ascontiguousarray(z.transpose(1, 0, 2, 3)).reshape(-1, *raw.shape[2:])   # (T*C, h, w)
        sample = {"image": torch.from_numpy(image),
                  "valid": torch.from_numpy(valid.all(axis=0).any(axis=0))}
        if self.labels is not None:
            sample["mask"] = self.labels[query]["mask"]
        return sample


# ── construction ──────────────────────────────────────────────────────────────

def build_dataset(cfg, end_year, with_labels=False):
    dataset = {"embeddings": EmbeddingSeries, "s2": S2Series}[cfg.data.source](cfg, end_year)
    if with_labels:
        dataset.labels = LabelMask(
            paths=str(Path(cfg.paths.masks_dir) / f"champs_{cfg.data.label_year}_0&1.gpkg"),
            crs=CRS.from_epsg(cfg.data.crs), res=dataset.res[0], label_name="label")
    return dataset


def input_shape(cfg):
    """(T, C) : number of time steps and features per time step."""
    n_steps = cfg.data.n_years if cfg.data.source == "embeddings" else len(s2_months(cfg, cfg.data.label_year))
    return n_steps, cfg.data.n_bands[cfg.data.source]
