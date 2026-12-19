# Step 1: Data audit and splits

CS 566 term project, Ezgi Dönmez and Mehmet Adar Keser

These notes summarize what we found when we checked the RIAWELC folders before
training. All numbers come from `code/01_audit_and_split.py`. The full output is
in `data/audit_tables/audit_log.txt` and the tables are in `data/audit_tables/`.

## What we have

The dataset we downloaded has 24,407 PNG patches in three folders (training,
validation, testing) and four class folders:

| Folder | Class | Code | Label |
|---|---|---|---|
| Difetto1 | lack of penetration | LP | 0 |
| Difetto2 | porosity | PO | 1 |
| Difetto4 | crack | CR | 2 |
| NoDifetto | no defect | ND | 3 |

Every image is 227 × 227 and single-channel grayscale (PIL mode "L"). There are
no other sizes. We still plan to resize to 224 × 224 as written in the proposal,
since it is the standard ImageNet input size, but the difference is small.

Each filename starts with the ID of the radiograph it was cut from, for example
`RRT-30R_Img1_A80_S1_[9][58].png` comes from radiograph `RRT-30R`. We found 29
distinct radiographs (28 named `RRT-xxR` and one named `bam5`), which agrees with
the number reported in the RIAWELC-RS and RIAWELC-RG audits.

## Duplicates

We computed an MD5 hash for every file. 21,964 images are unique and 2,443 are
exact copies. All 2,443 copies follow the same pattern:

- every image in the original **testing** folder also exists in **training**,
  with the same filename and the same class;
- validation and training share no identical files;
- no image appears with two different labels.

So the original test set is not a test set at all: it is a subset of the training
data. Any accuracy reported on it measures memorization, not generalization. This
confirms what RIAWELC-RS reported.

We kept one copy of each image (the training copy), which leaves 21,964 images.
This number is also the same as in RIAWELC-RS.

We also noticed 30 files whose names end with " - Copia" (Italian for "copy"),
all porosity patches from radiograph RRT-40R (28 after removing duplicates).
Despite the name, none of them has a matching file without the suffix, so they
are ordinary patches with an odd filename. We kept them.

## Shared radiographs in the original split

Even after removing exact copies, the original split has a second problem. All
29 radiographs have patches in training, 27 of them also have patches in
validation, and 28 of them in testing. In other words, almost every radiograph
the model is evaluated on was also seen during training. Patches cut from the
same radiograph share the same film, exposure and weld, so a model can do well
by recognizing the radiograph instead of the defect.

## Our two splits

Both splits use the same 21,964 deduplicated images.

**Radiograph-level split (main protocol).** Every radiograph goes to exactly one
split. We reused the assignment from the RIAWELC-RS repository
(`scripts/00_resplit_by_radiograph.py`) so that our results can be compared with
theirs. Our counts match the numbers in their README exactly:

| Split | Radiographs | LP | PO | CR | ND | Total |
|---|---|---|---|---|---|---|
| train | 15 | 4,684 | 3,761 | 3,043 | 4,175 | 15,663 |
| val | 8 | 1,577 | 790 | 521 | 684 | 3,572 |
| test | 6 | 609 | 1,137 | 442 | 541 | 2,729 |

**Patch-level split (comparison).** We shuffled the images of each class
randomly (seed 42) and cut them into train, validation and test with exactly
the same counts as the table above. The two protocols therefore have the same
set sizes and the same class balance. The only thing that changes is whether
test radiographs are also seen in training. In this split, all 28 radiographs
that appear in test also have patches in train.

Any gap between the two protocols can then be read as the effect of radiograph
leakage, although it can also partly reflect which radiographs happened to land
in the test set.

## Things to keep in mind for training and the report

1. **The test set has a different class mix than training.** Porosity is 42% of
   the radiograph-level test set but 24% of training. This is one more reason to
   use macro-F1 as the main metric instead of accuracy.

2. **Cracks come from very few radiographs.** In training, almost all crack
   patches come from four radiographs (RRT-20R, RRT-26R, RRT-28R, RRT-27R, plus 24
   patches from RRT-107R). Validation cracks come from two (bam5, RRT-24R) and test
   cracks from three (RRT-42R, RRT-90R, RRT-29R). Crack performance on unseen
   radiographs may therefore be unstable, and this is worth discussing together
   with the CR/LP confusion.

3. **Per-radiograph evaluation has limits.** No test radiograph contains all four
   classes, and RRT-98R has only porosity. Per-radiograph accuracy and
   the defect-to-ND error rate make sense, but per-radiograph macro-F1 does not.

4. **Some radiographs are tiny.** RRT-09R and RRT-11R have only 5 and 4 patches.
   This doesn't matter for training, but it is good to know when reading the
   per-radiograph table.

5. **Validation is small for some classes.** Only 521 crack patches from two
   radiographs. Early stopping on validation macro-F1 is fine, but we should not
   over-tune hyperparameters on it.

## Files produced

| File | What it is |
|---|---|
| `data/image_list.csv` | one row per clean image: path, label, radiograph, MD5, both splits |
| `data/riawelc_clean.zip` | the 21,964 clean images in `<class code>/<filename>` folders, plus `image_list.csv` (441 MB) |
| `data/audit_tables/audit_log.txt` | full printed output of the script |
| `data/audit_tables/split_counts.csv` | the split tables above |
| `data/audit_tables/radiograph_summary.csv` | images per class for each radiograph, with its split |
| `data/audit_tables/original_split_by_radiograph.csv` | how each radiograph was spread over the original folders |
| `data/audit_tables/duplicate_groups.csv` | every duplicate group with where its copies were |
| `data/audit_tables/image_sizes.csv` | image size and mode counts |

The script is deterministic: running it again gives the same image list.
