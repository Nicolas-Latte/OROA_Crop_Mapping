"""Training logic: loss, augmentation, metrics, optimiser."""
import kornia.augmentation as K
import lightning.pytorch as pl
import torch
import torch.nn.functional as F
from torchmetrics.classification import MulticlassStatScores


def focal_loss(logits, target, weights, gamma):
    """Cross-entropy that down-weights the pixels already well classified."""
    ce = F.cross_entropy(logits, target, reduction="none")
    loss = (1 - torch.exp(-ce)) ** gamma * ce
    return (weights.to(logits.device)[target] * loss).mean()


def scores(stats, prefix):
    """Scores from the pixel counts of the whole epoch. stats: per class [TP, FP, TN, FN, support]."""
    tp, fp, fn = stats[:, 0].float(), stats[:, 1].float(), stats[:, 3].float()
    precision = tp / (tp + fp).clamp(min=1)
    recall = tp / (tp + fn).clamp(min=1)
    f1 = 2 * tp / (2 * tp + fp + fn).clamp(min=1)
    iou = tp / (tp + fp + fn).clamp(min=1)

    out = {f"{prefix}IoU": iou.mean(), f"{prefix}Acc": recall.mean()}       # mean over both classes
    for c in (0, 1):                                                        # 0 = non-crop, 1 = crop
        out.update({f"{prefix}Precision_cls{c}": precision[c], f"{prefix}Recall_cls{c}": recall[c],
                    f"{prefix}F1_cls{c}": f1[c], f"{prefix}IoU_cls{c}": iou[c]})
    return out


class CropModule(pl.LightningModule):
    def __init__(self, model, cfg):
        super().__init__()
        self.model, self.cfg = model, cfg
        t = cfg.training
        self.weights = torch.tensor(list(t.class_weights), dtype=torch.float32)
        # flips do not change what a pixel-wise model sees; kept to match the original training
        self.flips = K.AugmentationSequential(K.RandomHorizontalFlip(p=t.flip_prob),
                                              K.RandomVerticalFlip(p=t.flip_prob),
                                              data_keys=["image", "mask"])
        self.noise = K.AugmentationSequential(
            K.RandomGaussianNoise(mean=0.0, std=t[cfg.data.source].noise_std, p=t.noise_prob),
            data_keys=["image"])
        self.train_stats = MulticlassStatScores(num_classes=2, average=None)
        self.val_stats = MulticlassStatScores(num_classes=2, average=None)

    # ── augmentation (training only, on the GPU) ──────────────────────────────
    def hide_time_steps(self, x):
        """Zero random time steps of a patch, to tolerate missing years / months."""
        B, T = x.shape[0], self.model.n_steps
        drop = torch.rand(B, T, device=x.device) < self.cfg.training.drop_step_prob
        all_dropped = drop.all(dim=1)
        if all_dropped.any():                                   # always keep at least one step
            keep = torch.randint(T, (B,), device=x.device)
            drop[all_dropped, keep[all_dropped]] = False
        return x.masked_fill(drop.repeat_interleave(self.model.n_bands, dim=1)[:, :, None, None], 0.0)

    def on_after_batch_transfer(self, batch, dataloader_idx):
        if batch["mask"].dim() == 3:
            batch["mask"] = batch["mask"].unsqueeze(1)          # kornia expects (B, 1, H, W)
        if self.trainer.training:
            image = self.hide_time_steps(batch["image"])
            image, batch["mask"] = self.flips(image, batch["mask"])
            batch["image"] = self.noise(image)
        batch["mask"] = batch["mask"].squeeze(1).long()
        return batch

    # ── steps ─────────────────────────────────────────────────────────────────
    def _step(self, batch, stats, name):
        logits = self.model(batch["image"])
        loss = focal_loss(logits, batch["mask"], self.weights, self.cfg.training.focal_gamma)
        stats.update(logits.argmax(dim=1), batch["mask"])
        self.log(name, loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def training_step(self, batch, batch_idx):
        loss = self._step(batch, self.train_stats, "train_loss")
        if not torch.isfinite(loss):
            self.trainer.should_stop = True
        return loss

    def validation_step(self, batch, batch_idx):
        self._step(batch, self.val_stats, "val_loss")

    def _end_epoch(self, stats, prefix, keys=None):
        metrics = scores(stats.compute(), prefix)
        metrics = {k: v for k, v in metrics.items() if keys is None or k in keys}
        stats.reset()
        self.log_dict(metrics)
        print(f"epoch {self.current_epoch}  " + "  ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

    def on_validation_epoch_end(self):
        self._end_epoch(self.val_stats, "val_")

    def on_train_epoch_end(self):
        self._end_epoch(self.train_stats, "train_", keys=("train_IoU", "train_Acc"))

    # ── optimiser ─────────────────────────────────────────────────────────────
    def configure_optimizers(self):
        t = self.cfg.training
        optimizer = torch.optim.Adam(self.parameters(), lr=t.learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=t.lr_reduce_factor, patience=t.lr_reduce_patience, min_lr=t.lr_min)
        return {"optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "monitor": t.monitor, "interval": "epoch",
                                 "frequency": t.check_val_every, "strict": False}}
