# Medical Image Analysis System

A comprehensive computer vision system for classifying and segmenting medical images using deep learning. This project applies transfer learning with pre-trained CNNs for pneumonia detection from chest X-rays, implements a U-Net architecture for brain tumor segmentation from MRI scans, and uses Grad-CAM for model interpretability.

## Project Structure

```
├── source_code/
│   ├── __init__.py
│   ├── config.py          # Configuration management
│   ├── dataset.py         # Dataset classes for classification and segmentation
│   ├── models.py          # Model architectures (PneumoniaClassifier, UNet)
│   ├── preprocess.py      # Data preprocessing and splitting
│   ├── train_classifier.py # Classification model training pipeline
│   ├── train_segmentation.py # Segmentation model training pipeline
│   ├── evaluate.py        # Model evaluation and artifact generation
│   └── utils.py           # Metrics, Grad-CAM, plotting utilities
├── data/
│   ├── raw/               # Raw datasets
│   └── processed/         # Preprocessed data
│       ├── classification/
│       └── segmentation/
├── models/                # Trained model weights
├── output/                # Evaluation artifacts
│   ├── classification_metrics.json
│   ├── segmentation_metrics.json
│   ├── classification_predictions.csv
│   ├── segmentation_predictions/
│   ├── grad_cam/
│   └── plots/
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── requirements.txt
├── run_pipeline.sh
└── README.md
```

## Datasets

- **Classification**: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) - Chest X-ray images labeled as NORMAL or PNEUMONIA.
- **Segmentation**: [Brain MRI Segmentation (LGG)](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) - Brain MRI scans with corresponding tumor masks.

## Methodology

### Classification (Pneumonia Detection)
- Transfer learning with **ResNet50** pre-trained on ImageNet
- Custom classification head with dropout regularization
- Class imbalance handling via weighted loss and weighted sampling
- Data augmentation: rotations, flips, brightness/contrast adjustments
- Metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC

### Segmentation (Brain Tumor)
- **U-Net** architecture built from scratch with encoder-decoder and skip connections
- Dice Loss + Binary Cross-Entropy hybrid loss function
- Data augmentation: rotations, flips, brightness adjustments
- Metrics: Dice Coefficient, IoU, Pixel Accuracy

### Interpretability
- **Grad-CAM** (Gradient-weighted Class Activation Mapping) highlights regions that influenced classification decisions
- Overlay heatmaps on original X-ray images for visual explanation

## Quick Start

### Prerequisites
- Docker and Docker Compose installed
- 8GB+ RAM recommended
- GPU optional but recommended for faster training

### Run the Complete Pipeline

```bash
docker-compose up
```

This will:
1. Build the Docker image with all dependencies
2. Preprocess the data using datasets found in `data/raw/`, with a synthetic-data fallback if the raw datasets are missing
3. Train the classification model
4. Train the segmentation model
5. Evaluate both models and generate all output artifacts

### Generate Outputs Only (if models are already trained)

```bash
docker-compose run analysis python -m source_code.evaluate
```

## Configuration

Copy `.env.example` to `.env` and adjust parameters:

```bash
cp .env.example .env
```

Key configuration options:

| Variable | Default | Description |
|----------|---------|-------------|
| `LEARNING_RATE` | 0.001 | Learning rate for both models |
| `BATCH_SIZE` | 16 | Training batch size |
| `EPOCHS` | 10 | Number of training epochs |
| `IMG_SIZE_CLASSIFICATION` | 224 | Input size for classification |
| `IMG_SIZE_SEGMENTATION` | 256 | Input size for segmentation |
| `VAL_SPLIT` | 0.15 | Validation set proportion |
| `TEST_SPLIT` | 0.15 | Test set proportion |
| `DEVICE` | auto | "cuda" or "cpu" |

## Output Artifacts

After the pipeline completes, the `output/` directory contains:

| File | Description |
|------|-------------|
| `classification_metrics.json` | Accuracy, precision, recall, F1, AUC, confusion matrix |
| `segmentation_metrics.json` | Dice coefficient, IoU, pixel accuracy |
| `classification_predictions.csv` | 10 sample predictions with confidence scores |
| `segmentation_predictions/` | 5 samples: original MRI, ground truth mask, predicted overlay |
| `grad_cam/` | 5 samples: original X-ray, Grad-CAM heatmap overlay |
| `plots/` | Training loss and accuracy curves |

## Running Without Docker

```bash
pip install -r requirements.txt
cp .env.example .env
python -m source_code.preprocess
python -m source_code.train_classifier
python -m source_code.train_segmentation
python -m source_code.evaluate
```

## Notes

- Models are trained for a limited number of epochs by default. Increase `EPOCHS` in `.env` for better performance.
- If the real datasets are already in `data/raw/`, they will be used directly.
- If the raw datasets are missing, the preprocessing step generates synthetic data so the pipeline can still run end to end.
