# Cropland mapping in Sahelian protected areas using AlphaEarth Foundation embeddings

Hugues Dethier, Alexandre Delplanque, Simon Lhoest, Philippe Lejeune, Nicolas Latte

*Submitted to Ecological Informatics.*

## About

Agricultural expansion increasingly threatens protected areas across the Sahel. This code maps
rainfed cereal fields in the Ouadi Rimé-Ouadi Achim Faunal Reserve (Chad) from satellite time
series.

A Long Short-Term Memory (LSTM) network classifies each pixel as crop or non-crop from its own
history. The input is a multi-year series of AlphaEarth Foundation embeddings; monthly Sentinel-2
composites can be used instead (`data.source` in `config.yaml`).

## Installation

```
pip install -r requirements.txt
```

## Usage

Set the paths in `config.yaml`, then run:

```
python prepare_masks.py     # labels and study area (run again after changing predict.year)
python train.py             # training and validation
python map_predict.py       # crop map of predict.year
python evaluate.py          # validation metrics of that map
```

## Files (reading order)

| File | Content |
|---|---|
| `config.yaml` | all parameters |
| `prepare_masks.py` | crop field polygons → labels (crop and surrounding non-crop) |
| `dataset.py` | input time series and label mask |
| `dataloader.py` | spatial cells, folds, batches |
| `model.py` | pixel-wise LSTM |
| `lightning_module.py` | loss, augmentation, metrics, optimiser |
| `train.py` | training entry point |
| `map_predict.py` | tiled inference → GeoTIFF |
| `evaluate.py` | training metrics, computed from a map |

## Validation

The study area is split into square spatial cells grouped in folds: one fold validates, the others
train. The validation fold also selects the best model, so its scores are not an independent test.

## Data

No data are included: neither the satellite rasters nor the digitised crop field polygons.

## Licence

MIT licence (see [LICENSE](LICENSE)).

## Citation

[to be added after publication]
