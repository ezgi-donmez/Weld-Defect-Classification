"""
01_audit_and_split.py

CS 566 Term Project - Weld Defect Classification on Radiographic Images
Ezgi Dönmez & Mehmet Adar Keser

This is step 1 of our project. Before training anything, we want to know
what is really inside the RIAWELC folders and build splits we can trust.

What the script does:
  1. Reads every patch in the original folders (training / validation / testing).
  2. Checks image sizes and color modes.
  3. Finds exact duplicate images with MD5 hashes and keeps one copy of each.
  4. Reads the source radiograph ID from each filename and checks whether the
     original split puts patches of the same radiograph in different subsets.
  5. Builds two splits on the same deduplicated pool of images:
       split_radiograph : every radiograph goes to exactly one split
                          (we reuse the assignment published by RIAWELC-RS)
       split_patch      : random patch-level split with the same number of
                          images per class in each split, so the only
                          difference between the two is radiograph sharing
  6. Saves image_list.csv (one row per image), some summary tables and a zip of the clean images
     that we upload to Google Drive for training on Colab.

How to run (from the project folder):
    python code/01_audit_and_split.py
    python code/01_audit_and_split.py --dataset-dir "path/to/DB - Copy"   (other location)

Only needs pandas, numpy and Pillow. Takes a few minutes, mostly for hashing.
"""

import argparse
import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "riawelc" / "RIAWELC_dataset" / "DB - Copy"

OUTPUT_DIR = PROJECT_DIR / "data"
TABLE_DIR = OUTPUT_DIR / "audit_tables"
ZIP_PATH = OUTPUT_DIR / "riawelc_clean.zip"

SEED = 42  # used for the random patch-level split
MAKE_ZIP = True

ORIGINAL_SPLITS = ["training", "validation", "testing"]

# Folder name -> (short code, readable name, integer label).
# The folder names are Italian ("Difetto" = defect). The mapping comes from
# the RIAWELC paper and is the same one we wrote in our proposal.
CLASS_INFO = {
    "Difetto1": ("LP", "lack of penetration", 0),
    "Difetto2": ("PO", "porosity", 1),
    "Difetto4": ("CR", "crack", 2),
    "NoDifetto": ("ND", "no defect", 3),
}
CLASS_ORDER = ["LP", "PO", "CR", "ND"]

# Radiograph-level split from RIAWELC-RS (github.com/thfmn/riawelc-rs,
# scripts/00_resplit_by_radiograph.py). We copy it instead of making our own
# so that our numbers can be compared with theirs.
RADIOGRAPH_SPLIT = {
    # train: 15 radiographs
    "RRT-09R": "train", "RRT-107R": "train", "RRT-11R": "train",
    "RRT-12R": "train", "RRT-13R": "train", "RRT-15R": "train",
    "RRT-20R": "train", "RRT-26R": "train", "RRT-27R": "train",
    "RRT-28R": "train", "RRT-39R": "train", "RRT-40R": "train",
    "RRT-88R": "train", "RRT-94R": "train", "RRT-99R": "train",
    # validation: 8 radiographs
    "RRT-24R": "val", "bam5": "val", "RRT-23R": "val", "RRT-101R": "val",
    "RRT-105R": "val", "RRT-97R": "val", "RRT-31R": "val", "RRT-102R": "val",
    # test: 6 radiographs
    "RRT-90R": "test", "RRT-29R": "test", "RRT-42R": "test",
    "RRT-22R": "test", "RRT-30R": "test", "RRT-98R": "test",
}

# Patch counts reported in the RIAWELC-RS README after deduplication.
# We only use these to check that we rebuilt the same split.
RS_REPORTED_COUNTS = {
    "train": {"CR": 3043, "LP": 4684, "ND": 4175, "PO": 3761},
    "val":   {"CR": 521,  "LP": 1577, "ND": 684,  "PO": 790},
    "test":  {"CR": 442,  "LP": 609,  "ND": 541,  "PO": 1137},
}


# ---------------------------------------------------------------------------
# Small helper functions
# ---------------------------------------------------------------------------

def get_radiograph_id(filename):
    """'RRT-30R_Img1_A80_S1_[9][58].png' -> 'RRT-30R' (everything before '_Img')."""
    return filename.split("_Img")[0]


def read_image_info(path):
    """Read the file once and return (md5, width, height, mode).

    MD5 is computed on the raw file bytes: same hash = exactly the same file.
    """
    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as img:
        width, height = img.size
        mode = img.mode
    return hashlib.md5(data).hexdigest(), width, height, mode


def print_header(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def count_table(df, split_column):
    """Number of images per split (rows) and class (columns), with totals."""
    table = pd.crosstab(df[split_column], df["class_code"])
    table = table.reindex(index=["train", "val", "test"], columns=CLASS_ORDER, fill_value=0)
    table["total"] = table.sum(axis=1)
    return table


# ---------------------------------------------------------------------------
# Step 1: read all files
# ---------------------------------------------------------------------------

def scan_dataset():
    rows = []
    for original_split in ORIGINAL_SPLITS:
        for folder_name, (code, name, label) in CLASS_INFO.items():
            folder = DATASET_DIR / original_split / folder_name
            for path in sorted(folder.glob("*.png")):
                md5, width, height, mode = read_image_info(path)
                rows.append({
                    "original_split": original_split,
                    "class_folder": folder_name,
                    "class_code": code,
                    "class_name": name,
                    "label": label,
                    "filename": path.name,
                    "radiograph_id": get_radiograph_id(path.name),
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "md5": md5,
                    "source_path": str(path),
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    global DATASET_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR,
                        help="folder that contains training/, validation/, testing/")
    DATASET_DIR = parser.parse_args().dataset_dir

    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    # ----- Step 1: read files ------------------------------------------------
    print_header("Step 1: Reading all images")
    df = scan_dataset()
    print(f"Images found: {len(df)}")
    print("\nImages per original folder and class:")
    print(pd.crosstab(df["original_split"], df["class_code"])
          .reindex(index=ORIGINAL_SPLITS, columns=CLASS_ORDER))

    n_copia = df["filename"].str.contains(" - Copia").sum()
    print(f"\nFiles whose name ends with ' - Copia' (Italian for 'copy'): {n_copia}")

    # ----- Step 2: image sizes ------------------------------------------------
    print_header("Step 2: Image sizes and color modes")
    sizes = df.groupby(["width", "height", "mode"]).size().reset_index(name="n_images")
    print(sizes.to_string(index=False))
    sizes.to_csv(TABLE_DIR / "image_sizes.csv", index=False)

    # ----- Step 3: exact duplicates ------------------------------------------
    print_header("Step 3: Exact duplicates (same MD5 hash)")
    df["n_copies"] = df.groupby("md5")["md5"].transform("size")
    n_unique = df["md5"].nunique()
    print(f"Unique images: {n_unique}")
    print(f"Extra copies:  {len(df) - n_unique}")

    dup = df[df["n_copies"] > 1]
    groups = dup.groupby("md5").agg(
        n_copies=("md5", "size"),
        original_splits=("original_split", lambda s: "+".join(sorted(set(s)))),
        classes=("class_code", lambda s: "+".join(sorted(set(s)))),
        radiographs=("radiograph_id", lambda s: "+".join(sorted(set(s)))),
        same_filename=("filename", lambda s: s.nunique() == 1),
        example_file=("filename", "first"),
    ).reset_index()
    groups.to_csv(TABLE_DIR / "duplicate_groups.csv", index=False)

    print(f"Duplicate groups (one image stored 2+ times): {len(groups)}")
    print("\nWhere the copies are:")
    print(groups["original_splits"].value_counts().to_string())

    # A duplicate with two different labels would be a labeling error
    conflicts = groups[groups["classes"].str.contains(r"\+")]
    print(f"\nGroups with conflicting class labels: {len(conflicts)}")
    print(f"Groups where all copies have the same filename: "
          f"{groups['same_filename'].sum()} of {len(groups)}")

    # Is the original testing folder just a copy of other images?
    train_hashes = set(df.loc[df["original_split"] == "training", "md5"])
    val_hashes = set(df.loc[df["original_split"] == "validation", "md5"])
    test_hashes = set(df.loc[df["original_split"] == "testing", "md5"])
    print(f"\nOriginal testing images that also exist in training:   "
          f"{len(test_hashes & train_hashes)} of {len(test_hashes)}")
    print(f"Original testing images that also exist in validation: "
          f"{len(test_hashes & val_hashes)} of {len(test_hashes)}")
    print(f"Original validation images that also exist in training: "
          f"{len(val_hashes & train_hashes)} of {len(val_hashes)}")

    # Keep one copy per hash. If the same image appears in more than one
    # folder, we keep the training copy first, then validation, then testing.
    # Images with conflicting labels are dropped completely.
    split_priority = {"training": 0, "validation": 1, "testing": 2}
    df["priority"] = df["original_split"].map(split_priority)
    clean = (df[~df["md5"].isin(conflicts["md5"])]
             .sort_values(["priority", "class_code", "filename"])
             .drop_duplicates(subset="md5", keep="first")
             .copy())
    print(f"\nImages left after removing duplicates: {len(clean)}")

    # ----- Step 4: leakage in the original split -----------------------------
    print_header("Step 4: Do the original folders share radiographs?")
    print(f"Distinct radiographs in the whole dataset: {df['radiograph_id'].nunique()}")

    rad_by_split = pd.crosstab(df["radiograph_id"], df["original_split"])
    rad_by_split = rad_by_split.reindex(columns=ORIGINAL_SPLITS, fill_value=0)
    rad_by_split.to_csv(TABLE_DIR / "original_split_by_radiograph.csv")

    for split in ORIGINAL_SPLITS:
        n = (rad_by_split[split] > 0).sum()
        print(f"Radiographs with at least one patch in {split:<10}: {n}")
    pairs = [("training", "validation"), ("training", "testing"), ("validation", "testing")]
    for a, b in pairs:
        shared = ((rad_by_split[a] > 0) & (rad_by_split[b] > 0)).sum()
        print(f"Radiographs shared by {a} and {b}: {shared}")

    # ----- Step 5a: radiograph-level split -----------------------------------
    print_header("Step 5a: Radiograph-level split (RIAWELC-RS assignment)")
    missing = sorted(set(clean["radiograph_id"]) - set(RADIOGRAPH_SPLIT))
    if missing:
        raise ValueError(f"These radiographs have no split assigned: {missing}")

    clean["split_radiograph"] = clean["radiograph_id"].map(RADIOGRAPH_SPLIT)
    rg_counts = count_table(clean, "split_radiograph")
    print(rg_counts)

    expected = pd.DataFrame(RS_REPORTED_COUNTS).T.reindex(
        index=["train", "val", "test"], columns=CLASS_ORDER)
    difference = rg_counts[CLASS_ORDER] - expected
    if (difference == 0).all().all():
        print("\nOK: counts match the RIAWELC-RS README exactly.")
    else:
        print("\nCounts differ from the RIAWELC-RS README (ours minus theirs):")
        print(difference)

    # Sanity check: no radiograph in two splits
    n_splits_per_rad = clean.groupby("radiograph_id")["split_radiograph"].nunique()
    assert (n_splits_per_rad == 1).all(), "A radiograph ended up in more than one split!"
    print("OK: every radiograph is in exactly one split.")

    # ----- Step 5b: patch-level split ----------------------------------------
    print_header("Step 5b: Random patch-level split (same class counts)")
    # For each class we shuffle its images and cut them into train/val/test
    # with exactly the same sizes as in the radiograph-level split. This way
    # both protocols have identical set sizes and class balance.
    rng = np.random.default_rng(SEED)
    clean["split_patch"] = ""
    for code in CLASS_ORDER:
        index = clean.index[clean["class_code"] == code].to_numpy()
        index = rng.permutation(index)
        n_train = rg_counts.loc["train", code]
        n_val = rg_counts.loc["val", code]
        clean.loc[index[:n_train], "split_patch"] = "train"
        clean.loc[index[n_train:n_train + n_val], "split_patch"] = "val"
        clean.loc[index[n_train + n_val:], "split_patch"] = "test"

    print(count_table(clean, "split_patch"))
    test_rads = set(clean.loc[clean["split_patch"] == "test", "radiograph_id"])
    train_rads = set(clean.loc[clean["split_patch"] == "train", "radiograph_id"])
    print(f"\nIn this split, {len(test_rads & train_rads)} of the {len(test_rads)} "
          f"test radiographs also have patches in train.")

    # ----- Step 6: save outputs ----------------------------------------------
    print_header("Step 6: Saving outputs")

    # Path inside the zip: <class code>/<filename>. Check names stay unique.
    clean["image_path"] = clean["class_code"] + "/" + clean["filename"]
    assert clean["image_path"].is_unique, "Two different images would get the same path"

    columns_to_save = ["image_path", "label", "class_code", "class_name",
                        "radiograph_id", "original_split", "md5",
                        "split_radiograph", "split_patch"]
    image_list = clean[columns_to_save].sort_values("image_path").reset_index(drop=True)
    image_list.to_csv(OUTPUT_DIR / "image_list.csv", index=False)
    print(f"Saved data/image_list.csv ({len(image_list)} rows)")

    split_counts = pd.concat({
        "radiograph_level": count_table(clean, "split_radiograph"),
        "patch_level": count_table(clean, "split_patch"),
    })
    split_counts.to_csv(TABLE_DIR / "split_counts.csv")

    rad_summary = pd.crosstab(clean["radiograph_id"], clean["class_code"])
    rad_summary = rad_summary.reindex(columns=CLASS_ORDER, fill_value=0)
    rad_summary["total"] = rad_summary.sum(axis=1)
    rad_summary.insert(0, "split_radiograph", rad_summary.index.map(RADIOGRAPH_SPLIT))
    rad_summary = rad_summary.sort_values(["split_radiograph", "total"], ascending=[False, False])
    rad_summary.to_csv(TABLE_DIR / "radiograph_summary.csv")
    print("Saved summary tables to data/audit_tables/")

    if MAKE_ZIP:
        # PNGs are already compressed, so ZIP_STORED (no extra compression)
        # is much faster and the file is about the same size.
        with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_STORED) as zf:
            for _, row in clean.iterrows():
                zf.write(row["source_path"], arcname="riawelc_clean/" + row["image_path"])
            zf.write(OUTPUT_DIR / "image_list.csv", arcname="riawelc_clean/image_list.csv")
        size_mb = ZIP_PATH.stat().st_size / 1e6
        print(f"Saved data/{ZIP_PATH.name} ({size_mb:.0f} MB, {len(clean)} images)")

    print("\nDone.")


if __name__ == "__main__":
    main()
