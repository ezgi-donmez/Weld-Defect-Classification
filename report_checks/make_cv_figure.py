"""Draws the cross-validation figure of the report (Figure 7) from the saved predictions of 02_cross_validation.ipynb.
Run: python make_cv_figure.py     (needs pandas, matplotlib)"""
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).parent; RES = HERE.parent / "results_cv"; OUT = HERE / "figures"; OUT.mkdir(exist_ok=True)
cv = pd.read_csv(RES / "cv_all_predictions.csv"); groups = pd.read_csv(RES / "cv_per_radiograph_and_class.csv")
BLUE, ORANGE, GREY = "#1F4E8C", "#C65D00", "#6B6B6B"
plt.rcParams.update({"font.size": 9, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
film = pd.DataFrame({k: (cv[c] == cv.label).groupby(cv.radiograph_id).mean() for k, c in [("cnn", "cnn_seed42"), ("resnet18", "resnet18_seed42")]})
film = film[cv.groupby("radiograph_id").size() >= 20]
better = film.resnet18 > film.cnn
assert film.min().min() > 0 and len(film) == 27   # every film lies inside the axes
fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.6))
a.plot([0, 1.02], [0, 1.02], color=GREY, lw=.8, ls=":")
a.plot(film.cnn[better], film.resnet18[better], "o", ms=4.5, mfc=BLUE, mec="white", mew=.4, label=f"ResNet18 better ({better.sum()})")
a.plot(film.cnn[~better], film.resnet18[~better], "s", ms=5, mfc="white", mec=ORANGE, mew=1.2, label=f"CNN better ({(~better).sum()})")
for f, dx, dy, ha in [("RRT-30R", .035, -.02, "left"), ("bam5", -.035, 0, "right"), ("RRT-13R", 0, -.075, "center"), ("RRT-90R", -.035, 0, "right"), ("RRT-97R", 0, -.075, "center")]:
    a.text(film.cnn[f] + dx, film.resnet18[f] + dy, f, fontsize=7, ha=ha, va="center")
a.set(xlabel="accuracy, small CNN", ylabel="accuracy, ResNet18 (this work)", xlim=(-.05, 1.07), ylim=(-.05, 1.07))
b.plot([0, 1.02], [0, 1.02], color=GREY, lw=.8, ls=":")
rg = "RIAWELC-RG ConvNeXtV2-T"; ours = "ResNet18 pretrained"
big = groups[groups["class"].isin(["LP", "CR"]) & (groups.patches >= 20)]
for c, m, col in [("LP", "o", BLUE), ("CR", "^", ORANGE)]:
    g = big[big["class"] == c]; b.plot(g[rg], g[ours], m, ms=5, mfc=col, mec="white", mew=.4, label=c)
for f, c, dx, dy in [("bam5", "CR", .035, 0), ("RRT-30R", "LP", .04, -.01), ("RRT-40R", "LP", .035, 0), ("RRT-107R", "CR", 0, .075), ("RRT-90R", "CR", .035, 0), ("RRT-29R", "CR", .035, 0)]:
    r = big[(big.radiograph == f) & (big["class"] == c)].iloc[0]; b.text(r[rg] + dx, r[ours] + dy, f, fontsize=7, va="center")
b.set(xlabel="accuracy, ConvNeXtV2-T of [10]", ylabel="accuracy, ResNet18 (this work)", xlim=(-.05, 1.07), ylim=(-.05, 1.07))
for ax, t in [(a, "a"), (b, "b")]:
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(.52, .99), ncol=2, handletextpad=.1, columnspacing=.8)
    ax.text(-.19, 1.03, t, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
fig.subplots_adjust(wspace=.32); fig.savefig(OUT / "fig_cv.png")
