import os, numpy as np, cv2
from pathlib import Path

def main():
    base = Path(__file__).resolve().parent.parent / "data" / "raw"
    np.random.seed(42)

    # Classification: chest_xray/train/{NORMAL,PNEUMONIA}, chest_xray/val/{NORMAL,PNEUMONIA}
    class_dir = base / "chest_xray"
    for split, count in [("train", 40), ("val", 10)]:
        for cls in ["NORMAL", "PNEUMONIA"]:
            d = class_dir / split / cls; d.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                img = np.random.randint(30, 200, (224, 224, 3), dtype=np.uint8)
                if cls == "PNEUMONIA":
                    cv2.circle(img, (112, 112), 40, (250, 200, 200), -1)
                    cv2.circle(img, (112, 112), 20, (200, 180, 180), -1)
                cv2.imwrite(str(d / f"{cls.lower()}_{i:03d}.jpeg"), img)

    # Segmentation: brain_mri/kaggle_3m/patientXXX/{image,mask}
    seg_base = base / "brain_mri" / "kaggle_3m"
    for pid in range(1, 31):
        pdir = seg_base / f"patient{pid:03d}"; pdir.mkdir(parents=True, exist_ok=True)
        img = np.random.randint(0, 256, (256, 256), dtype=np.uint8)
        cv2.circle(img, (128, 128), 60, (150,), -1)
        mask = np.zeros((256, 256), dtype=np.uint8)
        if np.random.random() > 0.4:
            cx, cy = 128 + np.random.randint(-25, 25), 128 + np.random.randint(-25, 25)
            r = np.random.randint(15, 40)
            cv2.circle(mask, (cx, cy), r, 255, -1)
            cv2.circle(img, (cx, cy), r, 220, -1)
        cv2.imwrite(str(pdir / f"image_{pid:03d}.png"), img)
        cv2.imwrite(str(pdir / f"image_{pid:03d}_mask.png"), mask)

    print("Synthetic data generated successfully!")

if __name__ == "__main__":
    main()
