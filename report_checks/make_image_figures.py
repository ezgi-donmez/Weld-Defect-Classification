"""Draws Figures 1 and 5 of the report from the weld patches.
Run: python make_image_figures.py path/to/riawelc_clean.zip   (needs numpy, pandas, matplotlib, opencv-python)
Training patches are drawn at random (fixed seed); the RRT-30R patches are a random sample of the 196 LP patches
that the selected model misclassifies in all three seeds (results/systematic_errors_list.csv)."""
import io, sys, zipfile
from pathlib import Path
import cv2, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).parent; OUT = HERE / "figures"; OUT.mkdir(exist_ok=True)
z = zipfile.ZipFile(sys.argv[1])
df = pd.read_csv(io.BytesIO(z.read("riawelc_clean/image_list.csv"))); train = df[df.split_radiograph == "train"]
def get(p): return cv2.imdecode(np.frombuffer(z.read("riawelc_clean/" + p), np.uint8), 0)
clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(4, 4))
plt.rcParams["font.size"] = 8

names = {"LP": "lack of penetration (LP)", "PO": "porosity (PO)", "CR": "crack (CR)", "ND": "no defect (ND)"}
fig, ax = plt.subplots(2, 8, figsize=(8.4, 2.35))
fig.subplots_adjust(left=.03, right=.997, top=.9, bottom=.01, wspace=.05, hspace=.05)
for k, c in enumerate(names):
    for j, p in enumerate(train[train.class_code == c].sample(2, random_state=7).image_path):
        ax[0, 2*k+j].imshow(get(p), cmap="gray", vmin=0, vmax=255)
        ax[1, 2*k+j].imshow(clahe.apply(get(p)), cmap="gray", vmin=0, vmax=255)
    fig.text((ax[0, 2*k].get_position().x0 + ax[0, 2*k+1].get_position().x1) / 2, .93, names[c], ha="center", fontsize=9)
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
ax[0, 0].set_ylabel("original"); ax[1, 0].set_ylabel("CLAHE")
fig.savefig(OUT / "fig_examples.png", dpi=220)

err = pd.read_csv(HERE.parent / "results" / "systematic_errors_list.csv")
err = err[(err.radiograph_id == "RRT-30R") & (err["class"] == "LP")].image_path.sample(6, random_state=7)
rows = [("training LP", train[train.class_code == "LP"].sample(6, random_state=7).image_path), ("test LP (RRT-30R)", err),
        ("training CR", train[train.class_code == "CR"].sample(6, random_state=7).image_path)]
fig, ax = plt.subplots(3, 6, figsize=(8.4, 4.1))
fig.subplots_adjust(left=.055, right=.997, top=.995, bottom=.005, wspace=.04, hspace=.04)
for i, (title, paths) in enumerate(rows):
    for j, p in enumerate(paths):
        ax[i, j].imshow(get(p), cmap="gray", vmin=0, vmax=255); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        ax[i, j].text(8, 214, p.split("/")[1].split("_")[0], fontsize=9, color="white", bbox=dict(fc="black", ec="none", pad=1.2, alpha=.75))
    ax[i, 0].set_ylabel(title, fontsize=9)
fig.savefig(OUT / "fig_lp_errors.png", dpi=200)
