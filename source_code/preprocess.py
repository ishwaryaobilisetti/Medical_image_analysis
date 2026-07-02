import os
import shutil
import zipfile
import random
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from source_code.config import Config


def download_kaggle_dataset(dataset_path, dest_dir):
    try:
        import kagglehub
        path = kagglehub.dataset_download(dataset_path)
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        for item in Path(path).iterdir():
            if item.is_dir():
                shutil.copytree(item, dest_dir / item.name, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dest_dir / item.name)
        print(f"Downloaded {dataset_path} to {dest_dir}")
        return True
    except Exception as e:
        print(f"Could not download {dataset_path}: {e}")
        return False


def extract_zip(zip_path, extract_to):
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_to)
        print(f"Extracted {zip_path} to {extract_to}")
        return True
    except Exception as e:
        print(f"Could not extract {zip_path}: {e}")
        return False


def find_classification_raw(raw_dir):
    raw_dir = Path(raw_dir)
    candidates = []

    for d in [raw_dir / "chest_xray", raw_dir / "chest-xray-pneumonia",
              raw_dir / "chest-xray-images-pneumonia"]:
        if d.exists():
            candidates.append(d)

    for root, dirs, files in os.walk(raw_dir):
        if "NORMAL" in dirs and "PNEUMONIA" in dirs:
            candidates.append(Path(root))

    if not candidates:
        for z in raw_dir.glob("*.zip"):
            if "chest" in z.name.lower() or "pneumonia" in z.name.lower():
                extract_zip(z, raw_dir)
                return find_classification_raw(raw_dir)

    return candidates[0] if candidates else None


def find_segmentation_raw(raw_dir):
    raw_dir = Path(raw_dir)
    candidates = []

    for d in [raw_dir / "brain_mri", raw_dir / "kaggle_3m",
              raw_dir / "lgg-mri-segmentation"]:
        if d.exists():
            candidates.append(d)

    for z in raw_dir.glob("*.zip"):
        if "brain" in z.name.lower() or "mri" in z.name.lower() or "kaggle_3m" in z.name.lower():
            extract_zip(z, raw_dir)
            return find_segmentation_raw(raw_dir)

    return candidates[0] if candidates else None


def process_classification(raw_dir, output_dir, img_size, val_split, test_split):
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)

    images = []
    labels = []

    for split_name in os.listdir(raw_dir):
        split_dir = raw_dir / split_name
        if not split_dir.is_dir():
            continue
        for class_name in ["NORMAL", "PNEUMONIA"]:
            class_dir = split_dir / class_name
            if not class_dir.exists():
                continue
            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    images.append(str(class_dir / fname))
                    labels.append(class_name)

    if not images:
        print("No classification images found. Checking for raw structure...")
        for class_name in ["NORMAL", "PNEUMONIA"]:
            class_dir = raw_dir / class_name
            if class_dir.exists():
                for fname in os.listdir(class_dir):
                    if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                        images.append(str(class_dir / fname))
                        labels.append(class_name)

    print(f"Found {len(images)} classification images")
    if not images:
        raise RuntimeError("No classification images found in raw data")

    indices = list(range(len(images)))
    y_str = labels

    train_idx, temp_idx, _, temp_y = train_test_split(
        indices, y_str, test_size=(val_split + test_split),
        stratify=y_str, random_state=Config.SEED
    )

    rel_val = val_split / (val_split + test_split)
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=(1 - rel_val),
        stratify=temp_y, random_state=Config.SEED
    )

    for split_name, split_indices in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        for class_name in ["NORMAL", "PNEUMONIA"]:
            (output_dir / split_name / class_name).mkdir(parents=True, exist_ok=True)

        for i in split_indices:
            img = cv2.imread(images[i])
            if img is None:
                continue
            img = cv2.resize(img, (img_size, img_size))
            class_name = labels[i]
            fname = Path(images[i]).name
            out_path = output_dir / split_name / class_name / fname
            cv2.imwrite(str(out_path), img)

    print(f"Classification: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")


def process_segmentation(raw_dir, output_dir, img_size, val_split, test_split):
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)

    image_paths = []
    mask_paths = []

    if (raw_dir / "images").exists() and (raw_dir / "masks").exists():
        for fname in os.listdir(raw_dir / "images"):
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                image_paths.append(str(raw_dir / "images" / fname))
                mask_paths.append(str(raw_dir / "masks" / fname))
    else:
        for patient_dir in raw_dir.iterdir():
            if not patient_dir.is_dir():
                continue
            for fname in os.listdir(patient_dir):
                if fname.lower().endswith((".png", ".jpg", ".jpeg")) and "_mask" not in fname:
                    img_path = patient_dir / fname
                    base, ext = os.path.splitext(fname)
                    mask_candidates = [
                        patient_dir / f"{base}_mask{ext}",
                        patient_dir / f"{fname.replace('.', '_mask.')}",
                    ]
                    for mc in mask_candidates:
                        if mc.exists():
                            image_paths.append(str(img_path))
                            mask_paths.append(str(mc))
                            break

    if not image_paths:
        for root, dirs, files in os.walk(raw_dir):
            for fname in files:
                f_lower = fname.lower()
                if f_lower.endswith((".png", ".jpg", ".jpeg")) and "_mask" not in f_lower:
                    base, ext = os.path.splitext(fname)
                    mask_fname = f"{base}_mask{ext}"
                    mask_path = Path(root) / mask_fname
                    if mask_path.exists():
                        image_paths.append(str(Path(root) / fname))
                        mask_paths.append(str(mask_path))

    print(f"Found {len(image_paths)} segmentation pairs")
    if not image_paths:
        raise RuntimeError("No segmentation images found in raw data")

    indices = list(range(len(image_paths)))
    train_idx, temp_idx = train_test_split(
        indices, test_size=(val_split + test_split), random_state=Config.SEED
    )
    rel_val = val_split / (val_split + test_split)
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=(1 - rel_val), random_state=Config.SEED
    )

    for split_name, split_indices in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        img_out = output_dir / split_name / "images"
        mask_out = output_dir / split_name / "masks"
        img_out.mkdir(parents=True, exist_ok=True)
        mask_out.mkdir(parents=True, exist_ok=True)

        for i in split_indices:
            img = cv2.imread(image_paths[i], cv2.IMREAD_GRAYSCALE)
            mask = cv2.imread(mask_paths[i], cv2.IMREAD_GRAYSCALE)
            if img is None or mask is None:
                continue
            img = cv2.resize(img, (img_size, img_size))
            mask = cv2.resize(mask, (img_size, img_size))
            _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

            fname = Path(image_paths[i]).name
            cv2.imwrite(str(img_out / fname), img)
            cv2.imwrite(str(mask_out / fname), mask)

    print(f"Segmentation: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")


def main():
    Config.ensure_dirs()
    random.seed(Config.SEED)

    print("=== Step 1: Preprocessing Classification Data ===")
    class_raw = find_classification_raw(Config.RAW_CLASSIFICATION_DIR)
    if class_raw is None:
        print("Classification data not found locally. Generating synthetic data...")
        from source_code.generate_synthetic_data import generate_synthetic_chest_xray
        generate_synthetic_chest_xray(Config.RAW_CLASSIFICATION_DIR, Config.IMG_SIZE_CLASSIFICATION)
        class_raw = Config.RAW_CLASSIFICATION_DIR

    process_classification(
        class_raw,
        Config.CLASSIFICATION_DATA_DIR,
        Config.IMG_SIZE_CLASSIFICATION,
        Config.VAL_SPLIT,
        Config.TEST_SPLIT
    )

    print("\n=== Step 2: Preprocessing Segmentation Data ===")
    seg_raw = find_segmentation_raw(Config.RAW_SEGMENTATION_DIR)
    if seg_raw is None:
        print("Segmentation data not found locally. Generating synthetic data...")
        from source_code.generate_synthetic_data import generate_synthetic_brain_mri
        generate_synthetic_brain_mri(Config.RAW_SEGMENTATION_DIR / "kaggle_3m", Config.IMG_SIZE_SEGMENTATION)
        seg_raw = find_segmentation_raw(Config.RAW_SEGMENTATION_DIR)

    process_segmentation(
        seg_raw,
        Config.SEGMENTATION_DATA_DIR,
        Config.IMG_SIZE_SEGMENTATION,
        Config.VAL_SPLIT,
        Config.TEST_SPLIT
    )

    print("\n=== Preprocessing Complete ===")


if __name__ == "__main__":
    main()
