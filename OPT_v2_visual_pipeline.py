"""
OPT_v2_visual_pipeline.py
=========================
Optimized visual feature extraction + classifier training.

Improvements over baseline (AV_004 + AV_005):
  1. Low-frequency block-DCT (zigzag top-K, drop DC) instead of all 64 coefs
     → less noise, captures shape not brightness.
  2. Temporal mean + std pooling of per-frame features
     → adds dynamics, not just static lip shape.
  3. Use the FULL 70% training data (baseline had a train_size=0.3 bug
     that subsampled it to ~21% of total).
  4. Properly fit + save StandardScaler for downstream fusion.
  5. Keeps the SAME random_state=42 visual test split so results are
     directly comparable with the baseline numbers.

Run from project root.
"""
import os, sys, json, time
import numpy as np
import cv2 as cv
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

PROJ = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJ)
sys.path.insert(0, PROJ)

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
VALID_NAMES = [
    "Ahmed", "Amber", "Charlie", "Christopher", "Dominic",
    "Emad", "Emma", "Hannah", "Imogen", "Jess",
    "Josh", "Joshua", "Kailong", "Kira", "Manwel",
    "Mateusz", "Ngozi", "Riley", "Sivaprasath", "Zack"
]
LABEL_MAP = {n: i for i, n in enumerate(VALID_NAMES)}
ROI_ROOT = "data/processed_roi_fallback"
OUT_FEAT = "data/visual_features_v2"
os.makedirs(OUT_FEAT, exist_ok=True)

K_LOW_FREQ_PER_BLOCK = 15   # how many low-freq DCT coefs to keep per 8x8 block
DROP_DC = True              # drop the (0,0) DC coefficient — pure brightness
BLOCK_SIZE = 8

# zigzag indices for an 8x8 block, listed in low-to-high freq order.
def make_zigzag(n=8):
    order = []
    for s in range(2 * n - 1):
        if s % 2 == 0:
            for i in range(s + 1):
                j = s - i
                if i < n and j < n:
                    order.append((j, i))
        else:
            for i in range(s + 1):
                j = s - i
                if i < n and j < n:
                    order.append((i, j))
    return order

ZIGZAG = make_zigzag(BLOCK_SIZE)
START = 1 if DROP_DC else 0
KEEP_IDX = [r * BLOCK_SIZE + c for r, c in ZIGZAG[START:START + K_LOW_FREQ_PER_BLOCK]]

print(f"DCT config: keep top-{K_LOW_FREQ_PER_BLOCK} zigzag coefs / block, "
      f"drop_DC={DROP_DC} -> per-frame dim = {len(KEEP_IDX) * 64}")

PER_FRAME_DIM = len(KEEP_IDX) * 64   # 15 * 64 = 960
PER_VIDEO_DIM = PER_FRAME_DIM * 2    # mean + std → 1920


# ----------------------------------------------------------------------
# Feature extraction
# ----------------------------------------------------------------------
def block_dct_lowfreq(img_64x64_bgr):
    g = cv.cvtColor(img_64x64_bgr, cv.COLOR_BGR2GRAY)
    f = np.float32(g) / 255.0
    out = np.empty(PER_FRAME_DIM, dtype=np.float32)
    p = 0
    for vy in range(0, 64, BLOCK_SIZE):
        for vx in range(0, 64, BLOCK_SIZE):
            block = f[vy:vy + BLOCK_SIZE, vx:vx + BLOCK_SIZE]
            d = cv.dct(block).flatten()
            out[p:p + len(KEEP_IDX)] = d[KEEP_IDX]
            p += len(KEEP_IDX)
    return out


def extract_video_feature(folder):
    """Mean + std of per-frame low-freq DCT features over the 60 ROI frames."""
    pngs = sorted(f for f in os.listdir(folder) if f.lower().endswith(".png"))
    feats = []
    for name in pngs:
        img = cv.imread(os.path.join(folder, name))
        if img is None:
            continue
        feats.append(block_dct_lowfreq(img))
    if not feats:
        return None
    F = np.stack(feats, axis=0)  # (T, 960)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    return np.concatenate([mu, sd])  # (1920,)


# ----------------------------------------------------------------------
# Build dataset
# ----------------------------------------------------------------------
print("\n[1/3] Extracting v2 visual features ...")
X, y, paths = [], [], []
t0 = time.time()
for sp in VALID_NAMES:
    sp_dir = os.path.join(ROI_ROOT, sp)
    if not os.path.isdir(sp_dir):
        continue
    vids = sorted(d for d in os.listdir(sp_dir) if os.path.isdir(os.path.join(sp_dir, d)))
    for v in tqdm(vids, desc=f"{sp:12s}", leave=False):
        feat = extract_video_feature(os.path.join(sp_dir, v))
        if feat is None:
            continue
        X.append(feat)
        y.append(LABEL_MAP[sp])
        paths.append(os.path.join(sp_dir, v))
X = np.stack(X, axis=0).astype(np.float32)
y = np.array(y, dtype=np.int64)
paths = np.array(paths)
print(f"X = {X.shape}  y = {y.shape}  ({time.time()-t0:.1f}s)")

np.save(os.path.join(OUT_FEAT, "X_visual_v2.npy"), X)
np.save(os.path.join(OUT_FEAT, "y_visual_v2.npy"), y)
np.save(os.path.join(OUT_FEAT, "paths_visual_v2.npy"), paths)


# ----------------------------------------------------------------------
# Same split as baseline (random_state=42, 70/20/10)
# ----------------------------------------------------------------------
print("\n[2/3] Splitting (matched to baseline split for fusion comparability) ...")
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

X_tr, X_tmp, y_tr, y_tmp, p_tr, p_tmp = train_test_split(
    X, y, paths, test_size=0.30, random_state=42, stratify=y
)
X_val, X_te, y_val, y_te, p_val, p_te = train_test_split(
    X_tmp, y_tmp, p_tmp, test_size=1 / 3, random_state=42, stratify=y_tmp
)
# NOTE: deliberately NOT sub-sampling X_tr (this fixes the train_size=0.3 bug)
print(f"  train {X_tr.shape}  val {X_val.shape}  test {X_te.shape}")

scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_val_s = scaler.transform(X_val)
X_te_s = scaler.transform(X_te)

joblib.dump(scaler, "models/visual_scaler_v2.pkl")
np.save(os.path.join(OUT_FEAT, "X_visual_v2_test.npy"), X_te)
np.save(os.path.join(OUT_FEAT, "y_visual_v2_test.npy"), y_te)
np.save(os.path.join(OUT_FEAT, "paths_visual_v2_test.npy"), p_te)


# ----------------------------------------------------------------------
# Train multiple classifiers
# ----------------------------------------------------------------------
print("\n[3/3] Training classifiers ...")
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

models = {
    "logreg":   LogisticRegression(max_iter=3000, C=1.0),
    "svm_rbf":  SVC(kernel="rbf", C=10.0, gamma="scale", probability=True),
    "svm_lin":  SVC(kernel="linear", C=1.0, probability=True),
    "rf":       RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=42),
    "mlp":      MLPClassifier(hidden_layer_sizes=(512, 256), max_iter=600,
                              early_stopping=True, random_state=42),
}

results = {}
best_name, best_acc, best_model = None, -1, None
for name, m in models.items():
    t0 = time.time()
    m.fit(X_tr_s, y_tr)
    val_acc = accuracy_score(y_val, m.predict(X_val_s))
    test_acc = accuracy_score(y_te, m.predict(X_te_s))
    results[name] = {"val": float(val_acc), "test": float(test_acc),
                     "fit_sec": round(time.time() - t0, 1)}
    print(f"  {name:8s}  val={val_acc:.4f}  test={test_acc:.4f}  ({results[name]['fit_sec']}s)")
    if val_acc > best_acc:
        best_acc, best_name, best_model = val_acc, name, m

print(f"\n  -> best by val: {best_name} (val={best_acc:.4f})")
joblib.dump(best_model, "models/visual_v2_best.pkl")
with open("models/visual_v2_results.json", "w") as f:
    json.dump({"best": best_name, "all": results}, f, indent=2)

print("\nDONE - saved:")
print("  models/visual_v2_best.pkl")
print("  models/visual_scaler_v2.pkl")
print("  models/visual_v2_results.json")
print("  data/visual_features_v2/*")
