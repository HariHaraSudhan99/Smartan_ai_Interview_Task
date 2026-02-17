import os
import shutil
import random
import json
from pathlib import Path

# -------------------------------
# CONFIG
# -------------------------------
SOURCE_DIR = "Datasets"
OUTPUT_DIR = "Datasets_split"

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SEED = 42
random.seed(SEED)

# -------------------------------
# Helpers
# -------------------------------
def make_dir(path):
    os.makedirs(path, exist_ok=True)

def split_files(files):
    random.shuffle(files)

    n_total = len(files)
    n_train = int(n_total * TRAIN_RATIO)
    n_val = int(n_total * VAL_RATIO)

    train_files = files[:n_train]
    val_files = files[n_train:n_train + n_val]
    test_files = files[n_train + n_val:]

    return train_files, val_files, test_files

def copy_files(file_list, src_class_dir, dst_class_dir):
    make_dir(dst_class_dir)
    for f in file_list:
        src = os.path.join(src_class_dir, f)
        dst = os.path.join(dst_class_dir, f)
        shutil.copy2(src, dst)   # preserves metadata

# -------------------------------
# Main Logic
# -------------------------------
def split_dataset():
    source = Path(SOURCE_DIR)

    if not source.exists():
        raise FileNotFoundError(f"{SOURCE_DIR} not found")

    classes = [d for d in source.iterdir() if d.is_dir()]

    print(f"Found {len(classes)} classes")

    class_to_idx = {}
    
    for cls in classes:
        class_name = cls.name
        files = [f.name for f in cls.iterdir() if f.is_file()]

        if len(files) == 0:
            print(f"Skipping empty class: {class_name}")
            continue

        train_files, val_files, test_files = split_files(files)

        print(
            f"{class_name}: "
            f"train={len(train_files)}, "
            f"val={len(val_files)}, "
            f"test={len(test_files)}"
        )

        # destination folders
        train_dst = os.path.join(OUTPUT_DIR, "train", class_name)
        val_dst   = os.path.join(OUTPUT_DIR, "val", class_name)
        test_dst  = os.path.join(OUTPUT_DIR, "test", class_name)

        copy_files(train_files, cls, train_dst)
        copy_files(val_files, cls, val_dst)
        copy_files(test_files, cls, test_dst)
        
        # Build class to index mapping
        class_to_idx[class_name] = len(class_to_idx)

    # Convert to idx to class mapping and save as JSON
    idx_to_class = {str(v): k for k, v in class_to_idx.items()}
    
    os.makedirs("x3d_finetuned", exist_ok=True)
    with open("x3d_finetuned/labels.json", "w") as f:
        json.dump(idx_to_class, f, indent=2)
    
    print(f"\n✅ Saved class labels mapping to: x3d_finetuned/labels.json")
    print(f"Class to Index mapping: {class_to_idx}")
    print("\nDataset split completed!")

# -------------------------------
if __name__ == "__main__":
    split_dataset()
