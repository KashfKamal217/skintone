import argparse
from utils import visualize_samples
from datamodule import SkinToneDataModule
from model import SkinToneViT
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import CSVLogger
from predictor import SkinTonePredictor
import os

def main():
    MAIN_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_PATH = os.path.join(MAIN_DIR, "data_skintone (2)/data_skintone/data_skintone")

    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, choices=['visualize','train','predict'], required=True)
    parser.add_argument('--image', type=str, help='Path of image to predict')
    args = parser.parse_args()

    if args.mode == 'visualize':
        visualize_samples(DATA_PATH)

    elif args.mode == 'train':
        data_module = SkinToneDataModule(DATA_PATH, batch_size=16)
        model = SkinToneViT(num_classes=4, learning_rate=2e-5, warmup_epochs=3)

        checkpoint_callback = ModelCheckpoint(monitor='val_acc', dirpath='./checkpoints/', save_top_k=3, mode='max')
        early_stop_callback = EarlyStopping(monitor='val_acc', patience=5, mode='max')
        logger = CSVLogger(save_dir='./logs/', name='skin_tone_vit')

        trainer = pl.Trainer(
            max_epochs=5,
            callbacks=[checkpoint_callback, early_stop_callback],
            logger=logger,
            accelerator='auto',
            devices=1
        )
        trainer.fit(model, data_module)

    elif args.mode == 'predict':
        if not args.image:
            raise ValueError("Provide --image for prediction mode")
        best_model_path = './checkpoints/epoch=4-step=8960.ckpt'
        predictor = SkinTonePredictor(best_model_path)
        result = predictor.predict(args.image)
        print(result)

if __name__ == "__main__":
    main()
