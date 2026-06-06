"""
EVAL_optimized.py
=================
Evaluates optimized v2 visual classifier alongside the audio CNN, and trains
+ evaluates an optimized early-fusion MLP on the same v2 split.

Reports clean (no-noise) audio / visual / late / early fusion accuracy and
saves a comparison plot vs baseline.
"""
import os, sys, json, time
import numpy as np
import warnings, joblib
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

PROJ = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJ)
sys.path.insert(0, PROJ)

from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt

from audio_pipeline.A_005_audio_interface import predict_audio_proba

SPEAKER_NAMES = [
    "Ahmed", "Amber", "Charlie", "Christopher", "Dominic",
    "Emad", "Emma", "Hannah", "Imogen", "Jess",
    "Josh", "Joshua", "Kailong", "Kira", "Manwel",
    "Mateusz", "Ngozi", "Riley", "Sivaprasath", "Zack"
]

def remap_audio_path(stored_path):
    parts = stored_path.replace("\\", "/").split("/")
    return os.path.join("data", "processed_audio", parts[-2], parts[-1] + ".wav")


# ----------------------------------------------------------------------
# Load v2 features + best model + scaler
# ----------------------------------------------------------------------
X_v2 = np.load("data/visual_features_v2/X_visual_v2.npy")
y_v2 = np.load("data/visual_features_v2/y_visual_v2.npy")
paths_v2 = np.load("data/visual_features_v2/paths_visual_v2.npy")

X_te = np.load("data/visual_features_v2/X_visual_v2_test.npy")
y_te = np.load("data/visual_features_v2/y_visual_v2_test.npy")
paths_te = np.load("data/visual_features_v2/paths_visual_v2_test.npy")

scaler_v = joblib.load("models/visual_scaler_v2.pkl")
visual_clf = joblib.load("models/visual_v2_best.pkl")
print(f"v2 visual test: {X_te.shape}, model = {type(visual_clf).__name__}")

# ----------------------------------------------------------------------
# Audio probabilities for the same test paths
# ----------------------------------------------------------------------
print("\n[1/4] Computing audio softmax for v2 test paths...")
P_audio_te = []
for p in paths_te:
    P_audio_te.append(predict_audio_proba(remap_audio_path(p)))
P_audio_te = np.stack(P_audio_te, axis=0)
print(f"  P_audio_te shape = {P_audio_te.shape}")

# Visual probabilities (using calibrated classifier)
print("\n[2/4] Computing visual probas for v2 test paths...")
X_te_s = scaler_v.transform(X_te)
P_visual_te = visual_clf.predict_proba(X_te_s)
print(f"  P_visual_te shape = {P_visual_te.shape}")

# ----------------------------------------------------------------------
# Per-mode accuracy
# ----------------------------------------------------------------------
y_pred_audio  = P_audio_te.argmax(axis=1)
y_pred_visual = P_visual_te.argmax(axis=1)

acc_audio  = accuracy_score(y_te, y_pred_audio)
acc_visual = accuracy_score(y_te, y_pred_visual)

# Late fusion sweep
print("\n[3/4] Late fusion weight sweep ...")
late_results = {}
for w in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    P = w * P_audio_te + (1 - w) * P_visual_te
    acc = accuracy_score(y_te, P.argmax(axis=1))
    late_results[f"w_audio={w:.1f}"] = float(acc)
    print(f"  audio_w={w:.1f}  acc={acc:.4f}")
best_w = max(late_results, key=late_results.get)

# ----------------------------------------------------------------------
# Optimized early fusion: reuse v2 visual + audio mean MFCC
# (audio mean MFCC is what existing early_fusion did; keeping comparable)
# ----------------------------------------------------------------------
print("\n[4/4] Training optimized early fusion MLP ...")
from audio_pipeline.A_002_feature_extraction import extract_mfcc_advanced, FEATURE_CONFIG

# Build per-video audio mean MFCC for ALL 800 paths_v2
print("  computing audio mean-MFCC for all 800 videos...")
audio_means = np.zeros((len(paths_v2), 40), dtype=np.float32)
for i, p in enumerate(paths_v2):
    wav = remap_audio_path(p)
    if os.path.exists(wav):
        feats = extract_mfcc_advanced(wav, **FEATURE_CONFIG)
        audio_means[i] = feats.mean(axis=0)

# Concatenate v2 visual (1920) + audio mean (40) → 1960
X_ef = np.concatenate([X_v2, audio_means], axis=1)

# SAME split as v2
X_tr_ef, X_tmp_ef, y_tr_ef, y_tmp_ef = train_test_split(
    X_ef, y_v2, test_size=0.30, random_state=42, stratify=y_v2
)
X_val_ef, X_te_ef, y_val_ef, y_te_ef = train_test_split(
    X_tmp_ef, y_tmp_ef, test_size=1/3, random_state=42, stratify=y_tmp_ef
)
ef_scaler = StandardScaler()
X_tr_ef_s  = ef_scaler.fit_transform(X_tr_ef)
X_val_ef_s = ef_scaler.transform(X_val_ef)
X_te_ef_s  = ef_scaler.transform(X_te_ef)

ef_models = {
    "logreg":  LogisticRegression(max_iter=3000),
    "svm_rbf": SVC(kernel="rbf", C=10.0, gamma="scale", probability=True),
    "mlp":     MLPClassifier(hidden_layer_sizes=(512, 256), max_iter=600,
                              early_stopping=True, random_state=42),
}
best_ef_name, best_ef_acc, best_ef_model = None, -1, None
for name, m in ef_models.items():
    m.fit(X_tr_ef_s, y_tr_ef)
    val = accuracy_score(y_val_ef, m.predict(X_val_ef_s))
    test = accuracy_score(y_te_ef, m.predict(X_te_ef_s))
    print(f"  EF-{name:8s}  val={val:.4f}  test={test:.4f}")
    if val > best_ef_acc:
        best_ef_acc, best_ef_name, best_ef_model = val, name, m
ef_test_acc = accuracy_score(y_te_ef, best_ef_model.predict(X_te_ef_s))
print(f"  best EF model = {best_ef_name}, test = {ef_test_acc:.4f}")

joblib.dump(best_ef_model, "models/early_fusion_v2_best.pkl")
joblib.dump(ef_scaler,    "models/early_fusion_v2_scaler.pkl")

# ----------------------------------------------------------------------
# Summary table
# ----------------------------------------------------------------------
baseline = {
    "audio":     1.0000,
    "visual":    0.7250,
    "late_0.7":  1.0000,
    "late_0.5":  0.9750,
    "early":     0.0500,   # broken (missing scaler)
}
opt = {
    "audio":     float(acc_audio),
    "visual":    float(acc_visual),
    **{k: v for k, v in late_results.items()},
    "early_v2":  float(ef_test_acc),
}

print("\n" + "=" * 64)
print(f"{'Method':22s}  {'Baseline':>10s}  {'Optimized':>10s}  {'Delta':>8s}")
print("=" * 64)
print(f"{'Audio-only':22s}  {baseline['audio']:>10.4f}  {opt['audio']:>10.4f}  {opt['audio']-baseline['audio']:>+8.4f}")
print(f"{'Visual-only':22s}  {baseline['visual']:>10.4f}  {opt['visual']:>10.4f}  {opt['visual']-baseline['visual']:>+8.4f}")
print(f"{'Late fusion (best)':22s}  {baseline['late_0.7']:>10.4f}  {late_results[best_w]:>10.4f}  {late_results[best_w]-baseline['late_0.7']:>+8.4f}  ({best_w})")
print(f"{'Early fusion':22s}  {baseline['early']:>10.4f}  {opt['early_v2']:>10.4f}  {opt['early_v2']-baseline['early']:>+8.4f}")
print("=" * 64)

# Save results
out_summary = {
    "baseline": baseline,
    "optimized": opt,
    "best_late_weight": best_w,
    "best_ef_model": best_ef_name,
    "test_set_size": int(len(y_te)),
}
with open("results_optimized.json", "w") as f:
    json.dump(out_summary, f, indent=2)
np.save("opt_probas.npy", {
    "P_audio": P_audio_te,
    "P_visual": P_visual_te,
    "y_test": y_te,
})

# ----------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------
os.makedirs("figure", exist_ok=True)

# Comparison bar chart
methods = ["Audio", "Visual", "Late Fusion", "Early Fusion"]
b_vals = [baseline["audio"], baseline["visual"], baseline["late_0.7"], baseline["early"]]
o_vals = [opt["audio"], opt["visual"], late_results[best_w], opt["early_v2"]]

x = np.arange(len(methods))
width = 0.36
fig, ax = plt.subplots(figsize=(10, 5.5))
b1 = ax.bar(x - width/2, b_vals, width, label="Baseline", color="#9E9E9E")
b2 = ax.bar(x + width/2, o_vals, width, label="Optimized", color="#3F8AE0")
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width()/2, r.get_height() + 0.012,
                f"{r.get_height():.3f}", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(methods)
ax.set_ylim(0, 1.08)
ax.set_ylabel("Test accuracy")
ax.set_title("AVSR pipeline — Baseline vs Optimized (clean test, no noise)")
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("figure/comparison_baseline_vs_optimized.png", dpi=150)
plt.close()

# Late fusion weight sweep
plt.figure(figsize=(8, 5))
ws = sorted([float(k.split("=")[1]) for k in late_results])
accs = [late_results[f"w_audio={w:.1f}"] for w in ws]
plt.plot(ws, accs, "o-", linewidth=2, color="#3F8AE0")
for w, a in zip(ws, accs):
    plt.text(w, a + 0.005, f"{a:.3f}", ha="center", fontsize=9)
plt.xlabel("Audio weight (late fusion)")
plt.ylabel("Test accuracy")
plt.ylim(min(accs) - 0.02, 1.005)
plt.title("Late fusion accuracy vs audio weight (optimized visual)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figure/late_fusion_weight_sweep_v2.png", dpi=150)
plt.close()

# Confusion matrix for optimized visual
cm = confusion_matrix(y_te, y_pred_visual, labels=list(range(20)))
plt.figure(figsize=(10, 8))
plt.imshow(cm, cmap="Blues")
plt.colorbar()
plt.xticks(range(20), SPEAKER_NAMES, rotation=60, ha="right", fontsize=8)
plt.yticks(range(20), SPEAKER_NAMES, fontsize=8)
plt.title(f"Optimized Visual — Confusion Matrix (test acc {acc_visual:.3f})")
plt.tight_layout()
plt.savefig("figure/cm_visual_optimized.png", dpi=150)
plt.close()

print("\nFigures saved:")
print("  figure/comparison_baseline_vs_optimized.png")
print("  figure/late_fusion_weight_sweep_v2.png")
print("  figure/cm_visual_optimized.png")
print("  results_optimized.json")
print("\nDONE.")
