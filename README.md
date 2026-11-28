# Galaxy Morphology Classifier (LeViT)

[![Open In Colab](https://google.com)](https://google.com)

## Overview
This project uses deep learning to automatically classify galaxy morphologies from telescope images using the Galaxy Zoo dataset. It leverages a LeViT (Vision Transformer + Convolutional) architecture implemented in PyTorch and Hugging Face Transformers.

## Repository Contents
* **galaxy-zoo-with-levit (4).ipynb** — The complete Jupyter Notebook containing data preprocessing, model training, evaluation, and inference visualization.

## How to Run This Project

### Option 1: Kaggle (Recommended)
Because this notebook uses the Galaxy Zoo dataset directly from Kaggle's input directory:
1. Open [Kaggle](https://kaggle.com) and create a New Notebook.
2. Go to File > Import Notebook, select the GitHub tab, and paste this repository URL:
   https://github.com
3. In the right sidebar under Input, click + Add Input and attach the Galaxy Zoo - The Galaxy Challenge dataset.
4. Under Accelerator, select a GPU (e.g., T4 x2 or P100) and click Run All.

### Option 2: Google Colab
1. Click the "Open in Colab" badge at the top of this README.
2. Enable GPU acceleration via Runtime > Change runtime type > T4 GPU.
3. Upload or link the Galaxy Zoo dataset, then click Runtime > Run all.

## Technologies Used
* Language: Python
* Deep Learning: PyTorch, Hugging Face transformers, timm
* Data & Visualization: Pandas, NumPy, Matplotlib, Scikit-learn
