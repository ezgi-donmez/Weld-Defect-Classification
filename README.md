# Supplementary material: Weld Defect Classification on Radiographic Images

CS 566 Introduction to Deep Learning, Fall 2026, Özyeğin University
Ezgi Dönmez and Mehmet Adar Keser

This archive contains the report, the code, the notebooks with their output, and the result files behind the report. The raw images are not included because of their size (about 480 MB).

The cleaned images and other large files are on Google Drive. Anyone with the link can view and download them, no access request is needed: https://drive.google.com/drive/folders/1DBdUsoXAfzTcocl7NAN5GcUR5Aktqv5j

## Contents

```
CS566_Supplementary/
├── CS566_Final_Report_Weld_Defect_Classification.pdf   the report
├── code/01_audit_and_split.py      data audit, deduplication, and the two splits
├── notebooks/
│   ├── 01_train.ipynb                      39 training runs and the main analysis, with output and training log
│   └── 02_cross_validation.ipynb           cross-validation over all 29 radiographs, 20 runs, with output and training log
├── audit/                          saved output of the audit script
│   ├── image_list.csv                      21,964 unique images with class, radiograph, MD5, and both splits
│   ├── audit_log.txt, data_audit.md        log and notes
│   └── radiograph_summary.csv              patches per radiograph
├── run_files/                      settings, training history, and predictions of all 59 runs
│   ├── results/                            39 runs of 01_train.ipynb
│   └── results_cv/                         20 runs of 02_cross_validation.ipynb
├── results/                        metrics of all 39 runs and all result tables of 01_train.ipynb
├── results_cv/                     cross-validation scores, tables, and all predictions
└── report_checks/                  scripts for the figures and for the numbers that are not in the notebooks
```

## Google Drive folder

| Folder or file | Content |
|---|---|
| `riawelc_clean.zip` | the cleaned version of the raw images: 21,964 unique images after removing the 2,443 exact copies, sorted by class, with `image_list.csv`. The images themselves are unchanged (227 × 227). The notebooks train on this file. |
| `results/` | the 39 main runs: settings, training history, predictions, and trained weights (`best_model.pt`) |
| `results_cv/` | the 20 cross-validation runs, with trained weights |
| `analysis/` | all tables (CSV) and figures (PNG) of `01_train.ipynb` |
| `analysis_cv/` | all tables and figures of `02_cross_validation.ipynb` |
| `results_v1/` | four pilot runs with the first training rules (25 epochs, no scheduler) |

The tables, settings, histories, and predictions are also in this archive. Only the cleaned images, the trained weights, the pilot runs, and the separate figure files are on Drive alone.

## Checking the results without training

No GPU and no images are needed for this.

- `run_files/<results or results_cv>/<run name>/` has `settings.json`, `history.csv`, and `test_predictions.csv` of every run. The 39 main runs also have `val_predictions.csv`; the cross-validation notebook saves only the test predictions. The prediction files contain the true class (0 LP, 1 PO, 2 CR, 3 ND), the predicted class, and the class probabilities of every image, so every metric can be recomputed.
- The training logs of earlier sessions are in the notebooks, in a fold-out section below the training cell. The logs of four of the 39 main runs are not included; their `history.csv` files are complete.
- `results/all_runs_metrics.csv` has the validation and test metrics of the 39 main runs. The other files in `results/` are the tables saved by `01_train.ipynb`. Only `table_per_class_test.csv` is different: the small CNN was added to it.
- `results_cv/cv_all_predictions.csv` has the true class and the predicted class of every image for each cross-validated configuration. All scores of the cross-validation can be recomputed from it.
- `python report_checks/check_numbers.py` recomputes further numbers of the report from the saved test predictions of three configurations (small CNN, ResNet18 baseline, selected ResNet18; three seeds each) and from the cross-validation predictions. It needs pandas, NumPy, SciPy, and scikit-learn.

## Repeating the experiments

**1. Dataset.** Download RIAWELC from https://github.com/stefyste/RIAWELC and extract it to `riawelc/RIAWELC_dataset/DB - Copy/` with the subfolders `training`, `validation`, and `testing`. The script in the next step finds it there.

**2. Audit and splits** (local, a few minutes, no GPU; Python 3 with pandas, NumPy, and Pillow):

```
python code/01_audit_and_split.py
```

The script creates a folder `data/` next to `code/` with `image_list.csv`, `audit_tables/`, and `riawelc_clean.zip`. The first two correspond to the files in `audit/`. The script is deterministic.

**3. Google Drive.** Create the folder `MyDrive/CS566` and upload `data/riawelc_clean.zip` to it. The same file can also be downloaded from our Drive folder, so steps 1 and 2 can be skipped. The notebooks read the images from there and write all results to the same folder.

**4. Main experiments.** Open `notebooks/01_train.ipynb` in Google Colab with a T4 GPU runtime.

- For a first run, set `RUN_TRAINING = True` in section 1. The notebook is saved with `RUN_TRAINING = False`, which skips the training and only repeats the analysis of runs that are already on Drive.
- Run all cells. The 39 runs (13 configurations, three seeds) took 7.7 hours. Finished runs are skipped, so an interrupted session can be restarted.
- Each run is saved in `MyDrive/CS566/results/<run name>/` with `settings.json`, `history.csv`, `best_model.pt`, `val_predictions.csv`, and `test_predictions.csv`. Tables and figures go to `MyDrive/CS566/analysis/`.

**5. Cross-validation.** Run `notebooks/02_cross_validation.ipynb` in the same way. It has no `RUN_TRAINING` switch. The 20 runs (four configurations, five folds) took 2.9 hours. Each run folder has the same files except `val_predictions.csv`. Results go to `results_cv/` and `analysis_cv/` in the same Drive folder.

**Software.** Both notebooks were run on Google Colab in December 2026 with the preinstalled versions of PyTorch, torchvision, OpenCV, scikit-learn, SciPy, pandas, and NumPy. The last cross-validation session used Python 3.13.18, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, scikit-learn 1.6.1, NumPy 2.4.6, pandas 2.2.3, and OpenCV 4.14.0. The versions of the earlier sessions were not recorded. Small differences between GPU runs are possible even with the same seed.

## Splits

| Split | Rule | Train / val / test images |
|---|---|---|
| `split_radiograph` (main) | every radiograph belongs to exactly one subset (assignment of RIAWELC-RS) | 15,663 / 3,572 / 2,729 |
| `split_patch` (comparison) | random, with exactly the same number of images per class in each subset | 15,663 / 3,572 / 2,729 |

Both splits use the same pool of images and the same class counts. They differ in whether radiographs are shared between training and test, but their test images are also different, so a gap in the scores is not caused by leakage alone. Early stopping, the learning-rate schedule, and the choice of the best configuration use only the validation set. The test predictions are saved at the end of each run and are not used for these choices.

## Sources

- RIAWELC: B. Totino, F. Spagnolo, S. Perri (ICMECE 2022); S. Perri et al. (Manufacturing Letters 35, 2023). https://github.com/stefyste/RIAWELC
- Radiograph assignment of the main split: https://github.com/thfmn/riawelc-rs
- Test folds and per-radiograph ConvNeXtV2-T results: https://github.com/adamantoi84/riawelc-rg
