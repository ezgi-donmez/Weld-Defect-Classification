"""Numbers in the report that are computed from the saved predictions, not in 01_train.ipynb.
Run: python check_numbers.py      (needs pandas, numpy, scipy, scikit-learn)"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import f1_score
HERE = Path(__file__).parent
SEEDS = (42, 123, 456)            # labels: 0 LP, 1 PO, 2 CR, 3 ND
runs = pd.read_csv(HERE.parent / "results" / "all_runs_metrics.csv")

def ms(x): return f"{np.mean(x):.3f} +/- {np.std(x, ddof=1):.3f}"

for cfg in ["cnn_radiograph", "resnet18_radiograph", "resnet18_radiograph_lr1e-03"]:
    merged, without, err, err30, lpcr, missed_cr, missed = [], [], 0, 0, 0, 0, 0
    for s in SEEDS:
        d = pd.read_csv(HERE / "data" / "predictions" / f"{cfg}_seed{s}.csv")
        y, p = d.true_label.to_numpy(), d.pred_label.to_numpy()
        saved = runs[(runs.config == cfg) & (runs.seed == s) & (runs.subset == "test")].macro_f1.iloc[0]
        assert abs(f1_score(y, p, average="macro") - saved) < 1e-6
        merged.append(f1_score(np.where(y == 2, 0, y), np.where(p == 2, 0, p), average="macro"))
        film = (d.radiograph_id == "RRT-30R").to_numpy()
        without.append(f1_score(y[~film], p[~film], average="macro"))
        w = y != p
        err += w.sum(); err30 += (w & film).sum()
        lpcr += (((y == 0) & (p == 2)) | ((y == 2) & (p == 0))).sum()
        missed += ((y != 3) & (p == 3)).sum(); missed_cr += ((y == 2) & (p == 3)).sum()
    print(cfg)
    print("  macro-F1 with LP and CR merged:", ms(merged))
    print("  macro-F1 without film RRT-30R: ", ms(without))
    print(f"  share of errors: LP/CR confusion {lpcr/err:.1%}, film RRT-30R {err30/err:.1%}")
    print(f"  missed defects over 3 seeds: {missed}, of which cracks: {missed_cr}")

# Selected model: patches that are wrong in all three seeds, and the mean of the class probabilities of the three seeds
d = [pd.read_csv(HERE / "data" / "predictions" / f"resnet18_radiograph_lr1e-03_seed{s}.csv").set_index("image_path") for s in SEEDS]
d = [x.loc[d[0].index] for x in d]; y = d[0].true_label.to_numpy()
always_wrong = np.all([x.pred_label.to_numpy() != y for x in d], axis=0)
average = sum(x[["prob_LP", "prob_PO", "prob_CR", "prob_ND"]].to_numpy() for x in d).argmax(axis=1)
print(f"Selected model: {always_wrong.sum()} patches wrong in all three seeds, {(average[always_wrong] == y[always_wrong]).sum()} of them corrected by averaging the probabilities")

m = runs[runs.split == "radiograph"].groupby(["config", "subset"]).macro_f1.mean().unstack()
print("Spearman correlation, validation vs. test macro-F1 (10 configurations):", round(stats.spearmanr(m.val, m.test)[0], 2))
print("Total training time (h):", round(runs[runs.subset == "test"].minutes.sum() / 60, 1))

# Cross-validation (Section 5.6): the two steps from the small CNN to the pretrained ResNet18, and the missed defects
cv = pd.read_csv(HERE.parent / "results_cv" / "cv_all_predictions.csv")
CNN, SCRATCH, PRE = "cnn_seed42", "resnet18_scratch_seed42", "resnet18_seed42"
films, idx = np.unique(cv.radiograph_id, return_inverse=True)

def confusion(name):   # one 4 x 4 confusion matrix per film
    m = np.zeros((len(films), 4, 4)); np.add.at(m, (idx, cv.label, cv[name]), 1); return m

def macro(m):
    tp, total = np.diag(m), m.sum(0) + m.sum(1)
    return np.divide(2 * tp, total, out=np.zeros(4), where=total > 0).mean()

M = {name: confusion(name) for name in (CNN, SCRATCH, PRE)}
def steps(weights):    # (scratch - CNN) - (pretrained - scratch)
    f = {name: macro(np.tensordot(weights, M[name], 1)) for name in M}
    return 2 * f[SCRATCH] - f[CNN] - f[PRE]

rng = np.random.default_rng(1)
boot = [steps(np.bincount(rng.integers(0, len(films), len(films)), minlength=len(films))) for _ in range(10000)]
low, high = np.percentile(boot, [2.5, 97.5])
print(f"Cross-validation, step 'architecture' minus step 'pretraining': {steps(np.ones(len(films))):.3f} [{low:.3f}, {high:.3f}]")
missed = {name: (cv.label != 3) & (cv[name] == 3) for name in M}
print("  missed defects:", {name: int(m.sum()) for name, m in missed.items()}, "| both ResNet18 versions:", int((missed[PRE] & missed[SCRATCH]).sum()))
print("  missed cracks: ", {name: int((m & (cv.label == 2)).sum()) for name, m in missed.items()})
