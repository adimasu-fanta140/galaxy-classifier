"""
train.py — Fine-tune Zoobot on Galaxy10 DECals
================================================
Run this ONCE before launching the Streamlit app.
It downloads the dataset, trains the model, and saves the weights.

Usage:
    python train.py

Output:
    model/zoobot_finetuned.ckpt
"""

import os
import urllib.request
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pytorch_lightning as pl
from zoobot.pytorch.training import finetune
import h5py

# ==========================================
# CONFIG — change these if needed
# ==========================================
DATA_PATH      = 'data/Galaxy10_DECals.h5'
MODEL_SAVE_DIR = 'model'
CHECKPOINT_NAME = 'zoobot_finetuned.ckpt'
NUM_CLASSES    = 5
BATCH_SIZE     = 32
MAX_EPOCHS     = 10
LEARNING_RATE  = 1e-4
VAL_SPLIT      = 0.2    # 20% for validation
RANDOM_SEED    = 42

# ==========================================
# LABEL MAPPING
# Galaxy10 has 10 classes, we map to our 5
# ==========================================
GALAXY10_TO_5 = {
    0: 3,   # Disturbed Galaxies      → Irregular Galaxy
    1: 4,   # Merging Galaxies        → Merger
    2: 1,   # Round Smooth            → Elliptical Galaxy
    3: 1,   # In-between Smooth       → Elliptical Galaxy
    4: 1,   # Cigar Shaped Smooth     → Elliptical Galaxy
    5: 0,   # Barred Spiral           → Spiral Galaxy
    6: 0,   # Unbarred Tight Spiral   → Spiral Galaxy
    7: 0,   # Unbarred Loose Spiral   → Spiral Galaxy
    8: 2,   # Edge-on without Bulge   → Edge-on Disk
    9: 2,   # Edge-on with Bulge      → Edge-on Disk
}

CLASS_NAMES = ['Spiral Galaxy', 'Elliptical Galaxy', 'Edge-on Disk', 'Irregular Galaxy', 'Merger']

# ==========================================
# STEP 1 — Download Dataset
# ==========================================
def download_dataset():
    """
    Downloads Galaxy10 DECals HDF5 file (~2.5GB) if not already present.
    This is a real labeled dataset of 17,736 galaxy images across 10 classes.
    """
    os.makedirs('data', exist_ok=True)

    if os.path.exists(DATA_PATH):
        print(f"✅ Dataset already exists at {DATA_PATH}")
        return

    print("📥 Downloading Galaxy10 DECals dataset (~2.5GB). This will take a few minutes...")
    url = 'https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5'

    def show_progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        percent = min(downloaded / total_size * 100, 100)
        print(f"\r   Progress: {percent:.1f}%", end='', flush=True)

    urllib.request.urlretrieve(url, DATA_PATH, reporthook=show_progress)
    print(f"\n✅ Download complete: {DATA_PATH}")


# ==========================================
# STEP 2 — Dataset Class
# ==========================================
class GalaxyDataset(Dataset):
    """
    A simple PyTorch Dataset that holds galaxy images and their labels.
    __getitem__ is called automatically by the DataLoader to fetch one sample at a time.
    """
    def __init__(self, images, labels, transform=None):
        self.images = images      # numpy array of shape (N, 256, 256, 3)
        self.labels = labels      # numpy array of shape (N,) with values 0–4
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Convert numpy array → PIL Image (what transforms expect)
        img = Image.fromarray(self.images[idx])
        label = int(self.labels[idx])

        if self.transform:
            img = self.transform(img)

        # Zoobot expects a dict with 'image' and 'label' keys, not a plain tuple
        return {'image': img, 'label': label}


# ==========================================
# STEP 3 — Load and Split Data
# ==========================================
def load_and_split():
    """
    Reads the HDF5 file, maps 10 labels → 5, splits into train/val.
    """
    print("\n📂 Loading dataset from disk...")

    with h5py.File(DATA_PATH, 'r') as f:
        images    = f['images'][:]   # shape: (17736, 256, 256, 3)
        labels_10 = f['ans'][:]      # shape: (17736,) values 0–9

    # Map each of the 10 original labels to our 5 classes
    labels_5 = np.array([GALAXY10_TO_5[int(l)] for l in labels_10])

    print(f"   Total images : {len(images)}")
    print(f"   Class distribution:")
    for i, name in enumerate(CLASS_NAMES):
        count = np.sum(labels_5 == i)
        print(f"     [{i}] {name}: {count} images")

    # Shuffle and split
    rng = np.random.default_rng(RANDOM_SEED)
    indices = rng.permutation(len(images))
    n_val = int(len(images) * VAL_SPLIT)

    val_idx   = indices[:n_val]
    train_idx = indices[n_val:]

    return (images[train_idx], labels_5[train_idx],
            images[val_idx],   labels_5[val_idx])


# ==========================================
# STEP 4 — Define Transforms
# ==========================================
def get_transforms():
    """
    Training: augmentation (flips, rotation) to help the model generalise.
    Validation: only resize and normalize — no random changes.
    ImageNet normalization values work well since Zoobot's encoder was
    pre-trained on images using the same normalization.
    """
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    return train_transform, val_transform


# ==========================================
# STEP 5 — Train
# ==========================================
def main():
    print("=" * 50)
    print("  AstroVision-Advanced — Zoobot Fine-tuning")
    print("=" * 50)

    # 1. Download dataset if needed
    download_dataset()

    # 2. Load and split data
    train_images, train_labels, val_images, val_labels = load_and_split()

    # 3. Get transforms
    train_tf, val_tf = get_transforms()

    # 4. Create datasets and dataloaders
    train_dataset = GalaxyDataset(train_images, train_labels, transform=train_tf)
    val_dataset   = GalaxyDataset(val_images,   val_labels,   transform=val_tf)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    print(f"\n   Train samples : {len(train_dataset)}")
    print(f"   Val samples   : {len(val_dataset)}")

    # 5. Load pretrained Zoobot encoder + attach a fresh classifier head
    #    ConvNeXT Nano is a good balance of speed and accuracy on your RTX 3050
    print("\n🔭 Loading Zoobot pretrained encoder from HuggingFace...")
    model = finetune.FinetuneableZoobotClassifier(
        name='hf_hub:mwalmsley/zoobot-encoder-convnext_nano',
        num_classes=NUM_CLASSES,
        learning_rate=LEARNING_RATE,
        label_col='label'       # must match the key we return from __getitem__
    )

    # 6. Set up trainer
    #    accelerator='auto' means: use GPU if available, otherwise CPU
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS,
        accelerator='auto',
        devices=1,
        default_root_dir=MODEL_SAVE_DIR,
        enable_progress_bar=True,
        log_every_n_steps=10
    )

    # 7. Fine-tune
    print(f"\n🚀 Starting fine-tuning for {MAX_EPOCHS} epochs...\n")
    trainer.fit(model, train_loader, val_loader)

    # 8. Save final checkpoint
    save_path = os.path.join(MODEL_SAVE_DIR, CHECKPOINT_NAME)
    trainer.save_checkpoint(save_path)

    print(f"\n✅ Done! Model saved to: {save_path}")
    print("   Run the app with: streamlit run app.py")


if __name__ == '__main__':
    main()
