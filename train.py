"""Train and validate.  Results in work_dir/run_name/ :

    config.yaml, checkpoints/best.ckpt, logs/metrics.csv
"""
from pathlib import Path

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from omegaconf import OmegaConf

from dataloader import build_loaders
from dataset import build_dataset, input_shape
from lightning_module import CropModule
from model import PixelLSTM


def main():
    cfg = OmegaConf.load(Path(__file__).with_name("config.yaml"))
    t, step = cfg.training, cfg.training[cfg.data.source]
    out_dir = Path(cfg.paths.work_dir) / cfg.run_name
    if (out_dir / "checkpoints" / "best.ckpt").exists():
        raise SystemExit(f"{out_dir} already holds a trained model: choose another run_name.")
    out_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out_dir / "config.yaml")

    pl.seed_everything(cfg.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    # data
    dataset = build_dataset(cfg, cfg.data.label_year, with_labels=True)
    train_loader, val_loader = build_loaders(cfg, dataset)

    # model
    n_steps, n_bands = input_shape(cfg)
    module = CropModule(PixelLSTM(n_steps, n_bands, cfg.model.hidden_dim, cfg.model.n_layers), cfg)

    print(f"input: {cfg.data.source}, {n_steps} time steps x {n_bands} bands")
    print(f"batch {step.batch_size} x accumulate {step.accumulate} = {step.batch_size * step.accumulate} patches per update; "
          f"up to {step.batch_size * step.limit_train_batches} patches per epoch")

    trainer = pl.Trainer(
        max_epochs=t.max_epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="16-mixed",
        accumulate_grad_batches=step.accumulate,
        limit_train_batches=step.limit_train_batches,
        check_val_every_n_epoch=t.check_val_every,
        num_sanity_val_steps=0,
        logger=CSVLogger(save_dir=str(out_dir), name="logs", version=""),
        callbacks=[
            ModelCheckpoint(dirpath=out_dir / "checkpoints", filename="best", monitor=t.monitor, mode="max",
                            save_on_train_epoch_end=False),
            EarlyStopping(monitor=t.monitor, mode="max", patience=t.early_stop_patience,
                          check_on_train_epoch_end=False),
            LearningRateMonitor(logging_interval="epoch"),
        ],
    )
    trainer.fit(module, train_loader, val_loader)


if __name__ == "__main__":
    main()
