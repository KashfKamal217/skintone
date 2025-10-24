import torch
import pytorch_lightning as pl
from transformers import ViTForImageClassification

class SkinToneViT(pl.LightningModule):
    def __init__(self, num_classes=4, learning_rate=2e-5, warmup_epochs=5):
        super().__init__()
        self.save_hyperparameters()

        self.vit = ViTForImageClassification.from_pretrained(
            'google/vit-base-patch16-224',
            num_labels=num_classes,
            ignore_mismatched_sizes=True
        )

    def forward(self, pixel_values):
        return self.vit(pixel_values=pixel_values)

    def training_step(self, batch, batch_idx):
        images, labels = batch
        outputs = self(images)
        loss = outputs.loss if outputs.loss is not None else torch.nn.functional.cross_entropy(outputs.logits, labels)
        preds = torch.argmax(outputs.logits, dim=1)
        acc = (preds == labels).float().mean()
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train_acc', acc, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        images, labels = batch
        outputs = self(images)
        loss = outputs.loss if outputs.loss is not None else torch.nn.functional.cross_entropy(outputs.logits, labels)
        preds = torch.argmax(outputs.logits, dim=1)
        acc = (preds == labels).float().mean()
        self.log('val_loss', loss, on_epoch=True, prog_bar=True)
        self.log('val_acc', acc, on_epoch=True, prog_bar=True)
        return {'val_loss': loss, 'val_acc': acc}

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.learning_rate, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.trainer.max_epochs - self.hparams.warmup_epochs)
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=self.hparams.warmup_epochs)
        combined_scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_scheduler, scheduler], milestones=[self.hparams.warmup_epochs])
        return {'optimizer': optimizer, 'lr_scheduler': {'scheduler': combined_scheduler, 'interval': 'epoch'}}
