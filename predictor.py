import torch
from PIL import Image
from transformers import ViTImageProcessor
from model import SkinToneViT

class SkinTonePredictor:
    def __init__(self, checkpoint_path):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = SkinToneViT.load_from_checkpoint(checkpoint_path)
        self.model.to(self.device)
        self.model.eval()
        self.processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224')
        self.class_names = ['Fair', 'Medium', 'mid-light', 'Dark']

    def predict(self, image_path):
        image = Image.open(image_path).convert('RGB')
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(inputs['pixel_values'])
            probs = torch.nn.functional.softmax(outputs.logits, dim=1)
            conf, pred_class = torch.max(probs, 1)
        return {'class_name': self.class_names[pred_class.item()], 'confidence': conf.item()}
