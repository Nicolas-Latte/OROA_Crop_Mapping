"""Labels from the crop-field polygons. Run once before training.

For each year:  class 1 = crop fields, class 0 = a buffer ring around them.
Study area   :  union of those polygons over all years (training cells must lie inside).
Existing outputs are kept.
"""
from pathlib import Path

import geopandas as gpd
from omegaconf import OmegaConf
from shapely.ops import unary_union


def main():
    cfg = OmegaConf.load(Path(__file__).with_name("config.yaml"))
    masks_dir = Path(cfg.paths.masks_dir)
    masks_dir.mkdir(parents=True, exist_ok=True)
    training_years = range(cfg.data.label_year - cfg.data.n_years + 1, cfg.data.label_year + 1)

    mask_paths = []
    # predict.year (e.g. 2025) is added to evaluate its map; it is not part of the study area
    for year in sorted({*training_years, cfg.predict.year}):
        out = masks_dir / f"champs_{year}_0&1.gpkg"
        if year in training_years:
            mask_paths.append(out)
        if out.exists():
            continue
        source = Path(cfg.paths.embeddings_dir) / str(year) / f"champs_{year}.gpkg"
        if year not in training_years and not source.exists():
            print(f"no crop polygons for {year}: its map can be made but not evaluated")
            continue
        fields = gpd.read_file(source)
        fields = fields.to_crs(epsg=cfg.data.crs)               # metric CRS: buffer in metres
        fields["geometry"] = fields.geometry.buffer(0)          # repair invalid polygons
        crop = fields[fields.geometry.is_valid & ~fields.geometry.is_empty].union_all()
        ring = crop.buffer(cfg.data.buffer_m).difference(crop)
        gpd.GeoDataFrame({"label": [1, 0]}, geometry=[crop, ring], crs=fields.crs).to_file(out, driver="GPKG")
        print(f"saved {out.name}")

    study_area = Path(cfg.paths.study_area)
    if not study_area.exists():
        polygons = [g for p in mask_paths for g in gpd.read_file(p).geometry]
        gpd.GeoDataFrame(geometry=[unary_union(polygons)], crs=f"EPSG:{cfg.data.crs}").to_file(study_area, driver="GPKG")
        print(f"saved {study_area.name}")


if __name__ == "__main__":
    main()
