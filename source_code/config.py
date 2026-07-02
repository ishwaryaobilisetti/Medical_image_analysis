import os
from pathlib import Path


class Config:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    RAW_DATA_DIR = Path(os.getenv("RAW_DATA_DIR", PROJECT_ROOT / "data" / "raw"))
    PROCESSED_DATA_DIR = Path(os.getenv("PROCESSED_DATA_DIR", PROJECT_ROOT / "data" / "processed"))
    MODELS_DIR = Path(os.getenv("MODELS_DIR", PROJECT_ROOT / "models"))
    OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", PROJECT_ROOT / "output"))

    CLASSIFICATION_DATA_DIR = PROCESSED_DATA_DIR / "classification"
    SEGMENTATION_DATA_DIR = PROCESSED_DATA_DIR / "segmentation"

    RAW_CLASSIFICATION_DIR = RAW_DATA_DIR / "chest_xray"
    RAW_SEGMENTATION_DIR = RAW_DATA_DIR / "brain_mri"

    CLASSIFIER_MODEL_PATH = MODELS_DIR / os.getenv("CLASSIFIER_MODEL_PATH", "classifier.pth")
    SEGMENTATION_MODEL_PATH = MODELS_DIR / os.getenv("SEGMENTATION_MODEL_PATH", "segmentation.pth")

    CLASSIFICATION_METRICS_PATH = OUTPUT_DIR / "classification_metrics.json"
    SEGMENTATION_METRICS_PATH = OUTPUT_DIR / "segmentation_metrics.json"
    CLASSIFICATION_PREDICTIONS_PATH = OUTPUT_DIR / "classification_predictions.csv"
    SEGMENTATION_PREDICTIONS_DIR = OUTPUT_DIR / "segmentation_predictions"
    GRAD_CAM_DIR = OUTPUT_DIR / "grad_cam"
    PLOTS_DIR = OUTPUT_DIR / "plots"

    LEARNING_RATE = float(os.getenv("LEARNING_RATE", "0.001"))
    BATCH_SIZE = int(os.getenv("BATCH_SIZE", "16"))
    EPOCHS = int(os.getenv("EPOCHS", "10"))
    NUM_WORKERS = int(os.getenv("NUM_WORKERS", "2"))
    SEED = int(os.getenv("SEED", "42"))
    IMG_SIZE_CLASSIFICATION = int(os.getenv("IMG_SIZE_CLASSIFICATION", "224"))
    IMG_SIZE_SEGMENTATION = int(os.getenv("IMG_SIZE_SEGMENTATION", "256"))
    VAL_SPLIT = float(os.getenv("VAL_SPLIT", "0.15"))
    TEST_SPLIT = float(os.getenv("TEST_SPLIT", "0.15"))

    DEVICE = os.getenv("DEVICE", "cuda" if __import__("torch").cuda.is_available() else "cpu")

    KAGGLE_USERNAME = os.getenv("KAGGLE_USERNAME", "")
    KAGGLE_KEY = os.getenv("KAGGLE_KEY", "")

    @classmethod
    def ensure_dirs(cls):
        for d in [cls.RAW_DATA_DIR, cls.PROCESSED_DATA_DIR, cls.MODELS_DIR,
                  cls.OUTPUT_DIR, cls.CLASSIFICATION_DATA_DIR, cls.SEGMENTATION_DATA_DIR,
                  cls.PLOTS_DIR, cls.GRAD_CAM_DIR, cls.SEGMENTATION_PREDICTIONS_DIR]:
            d.mkdir(parents=True, exist_ok=True)
        for split in ["train", "val", "test"]:
            (cls.CLASSIFICATION_DATA_DIR / split).mkdir(parents=True, exist_ok=True)
            (cls.SEGMENTATION_DATA_DIR / split).mkdir(parents=True, exist_ok=True)
