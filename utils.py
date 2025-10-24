import random
import os
from PIL import Image
import matplotlib.pyplot as plt
import torchvision.transforms as transforms

# Example: get_transforms
def get_transforms(mode='train'):
    if mode == 'train':
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

def visualize_samples(data_dir, num_samples=8):
    classes = sorted(os.listdir(data_dir))
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    axes = axes.ravel()
    for idx, cls in enumerate(classes):
        cls_dir = os.path.join(data_dir, cls)
        images = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if images:
            img = Image.open(os.path.join(cls_dir, random.choice(images))).convert('RGB').resize((150, 150))
            axes[idx].imshow(img)
            axes[idx].set_title(cls)
            axes[idx].axis('off')
    plt.tight_layout()
    plt.show()
