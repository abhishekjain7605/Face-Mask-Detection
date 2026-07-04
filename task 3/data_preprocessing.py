import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
import pickle

# ─── CONFIG ───────────────────────────────────────────────────────────────────
DATASET_DIR = "dataset"         
IMG_SIZE    = 224               
TEST_SIZE   = 0.20               
RANDOM_SEED = 42

CATEGORIES  = ["with_mask", "without_mask"]


def load_and_preprocess(dataset_dir: str = DATASET_DIR):
    data, labels = [], []
    total = 0

    for category in CATEGORIES:
        folder = os.path.join(dataset_dir, category)
        if not os.path.isdir(folder):
            raise FileNotFoundError(
                f"Expected folder not found: {folder}\n"
                f"Make sure your dataset lives at ./{DATASET_DIR}/with_mask/ "
                f"and ./{DATASET_DIR}/without_mask/"
            )

        files = [f for f in os.listdir(folder)
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        print(f"  [{category}] {len(files)} images found")

        for fname in files:
            img_path = os.path.join(folder, fname)
            img = cv2.imread(img_path)
            if img is None:
                print(f"    ⚠  Could not read {img_path}, skipping.")
                continue

            # Resize → BGR→RGB → float32 normalization
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img.astype("float32") / 255.0

            data.append(img)
            labels.append(category)
            total += 1

    print(f"\n  Total images loaded: {total}")
    return np.array(data, dtype="float32"), np.array(labels)


def prepare_splits(data: np.ndarray, labels: np.ndarray):
    lb = LabelBinarizer()
    labels_enc = lb.fit_transform(labels)

    # with_mask → [1 0],  without_mask → [0 1]  (alphabetical order)
    # If only 2 classes, sklearn returns a single column → we expand it
    if labels_enc.shape[1] == 1:
        labels_enc = np.hstack([labels_enc, 1 - labels_enc])

    X_train, X_test, y_train, y_test = train_test_split(
        data, labels_enc,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=labels_enc
    )

    print(f"  Train samples : {len(X_train)}")
    print(f"  Test  samples : {len(X_test)}")
    print(f"  Classes       : {lb.classes_.tolist()}")
    return X_train, X_test, y_train, y_test, lb


def save_preprocessed(X_train, X_test, y_train, y_test, lb,
                       out_dir: str = "."):
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "X_train.npy"), X_train)
    np.save(os.path.join(out_dir, "X_test.npy"),  X_test)
    np.save(os.path.join(out_dir, "y_train.npy"), y_train)
    np.save(os.path.join(out_dir, "y_test.npy"),  y_test)
    with open(os.path.join(out_dir, "label_binarizer.pkl"), "wb") as f:
        pickle.dump(lb, f)
    print(f"\n  Preprocessed data saved to '{out_dir}/'")


# ─── MAIN ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  STEP 1 — Data Preprocessing")
    print("=" * 50)

    print("\n[1/3] Loading images …")
    data, labels = load_and_preprocess()

    print("\n[2/3] Splitting dataset …")
    X_train, X_test, y_train, y_test, lb = prepare_splits(data, labels)

    print("\n[3/3] Saving preprocessed arrays …")
    save_preprocessed(X_train, X_test, y_train, y_test, lb,
                      out_dir="preprocessed")

    print("\n✅  Preprocessing complete!")
