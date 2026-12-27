"""Section 3.3: near-duplicates before and after removing the smooth brightness gradient.
Run: python check_near_duplicates.py path/to/riawelc_clean.zip   (needs numpy, pandas, opencv-python)"""
import io, sys, zipfile
import cv2, numpy as np, pandas as pd
z = zipfile.ZipFile(sys.argv[1])
df = pd.read_csv(io.BytesIO(z.read("riawelc_clean/image_list.csv")))
raw = np.zeros((len(df), 32, 32), np.float32); high = np.zeros((len(df), 64, 64), np.float32)
for i, p in enumerate(df.image_path):
    im = cv2.imdecode(np.frombuffer(z.read("riawelc_clean/" + p), np.uint8), 0)
    im = cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA)
    raw[i] = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA)
    f = im.astype(np.float32)
    high[i] = cv2.resize(f - cv2.GaussianBlur(f, (0, 0), 12), (64, 64), interpolation=cv2.INTER_AREA)
def unit(a):
    a = a.reshape(len(a), -1); a = a - a.mean(1, keepdims=True)
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
for split in ["radiograph", "patch"]:
    tr, te = (np.where(df["split_" + split] == s)[0] for s in ["train", "test"])
    for name, a in [("raw 32x32", unit(raw)), ("high-pass 64x64", unit(high))]:
        best = (a[te] @ a[tr].T).max(1)
        print(split, name, {f"> {t}": f"{(best > t).mean():.1%}" for t in (.90, .95, .99)}, f"max {best.max():.3f}")
