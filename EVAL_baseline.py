"""
EVAL_baseline.py
================
Clean evaluation of existing baseline models on the held-out test set.
No noise injection — measures the actual model quality.
Run from project root.
"""
import os
import sys
import numpy as np
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

PROJ = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJ)
sys.path.insert(0, PROJ)

from sklearn.metrics import accuracy_score
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder
import joblib

from audio_pipeline.A_005_audio_interface import predict_audio_proba
from AV_006_visual_interface import predict_visual_proba

SPEAKER_NAMES = [
    "Ahmed", "Amber", "Charlie", "Christopher", "Dominic",
    "Emad", "Emma", "Hannah", "Imogen", "Jess",
    "Josh", "Joshua", "Kailong", "Kira", "Manwel",
    "Mateusz", "Ngozi", "Riley", "Sivaprasath", "Zack"
]

# ---------------- load test split ----------------
X_visual_test = np.load("data/visual_features/X_visual_test.npy")
y_test = np.load("data/visual_features/y_visual_test.npy")
path_test = np.load("data/visual_features/visual_test_paths.npy")
N = len(y_test)
print(f"Test set size: N = {N}")
print(f"Visual test shape: {X_visual_test.shape}")

# ---------------- per-sample predictions ----------------
def remap_audio_path(stored_path):
    """The stored path is the original developer's absolute path.
    We only need <speaker>/<video_stem> to rebuild the audio path locally."""
    parts = stored_path.replace("\\", "/").split("/")
    speaker = parts[-2]
    video_stem = parts[-1]
    return os.path.join("data", "processed_audio", speaker, video_stem + ".wav")

correct_audio, correct_visual = 0, 0
correct_late_07, correct_late_05 = 0, 0
P_audio_all, P_visual_all = [], []

for i in range(N):
    true_label = y_test[i]
    roi_vec = X_visual_test[i]
    audio_path = remap_audio_path(path_test[i])
    if not os.path.exists(audio_path):
        print(f"[WARN] missing audio: {audio_path}")
        continue

    P_audio = predict_audio_proba(audio_path)
    P_visual = predict_visual_proba(roi_vec)

    P_audio_all.append(P_audio)
    P_visual_all.append(P_visual)

    pred_audio = int(np.argmax(P_audio))
    pred_visual = int(np.argmax(P_visual))

    # late fusion at two weights
    P_late_07 = 0.7 * P_audio + 0.3 * P_visual
    P_late_05 = 0.5 * P_audio + 0.5 * P_visual
    pred_late_07 = int(np.argmax(P_late_07))
    pred_late_05 = int(np.argmax(P_late_05))

    if pred_audio  == true_label: correct_audio  += 1
    if pred_visual == true_label: correct_visual += 1
    if pred_late_07 == true_label: correct_late_07 += 1
    if pred_late_05 == true_label: correct_late_05 += 1

P_audio_all = np.array(P_audio_all)
P_visual_all = np.array(P_visual_all)

audio_acc = correct_audio / N
visual_acc = correct_visual / N
late_07_acc = correct_late_07 / N
late_05_acc = correct_late_05 / N

# ---------------- early fusion (MLP, audio = mean MFCC) ----------------
import librosa
ef_model = joblib.load("models/early_fusion_MLP.pkl")
correct_ef = 0
for i in range(N):
    audio_path = remap_audio_path(path_test[i])
    # advanced MFCC, then mean → 40-d (matches early_fusion training)
    from audio_pipeline.A_002_feature_extraction import extract_mfcc_advanced, FEATURE_CONFIG
    feats = extract_mfcc_advanced(audio_path, **FEATURE_CONFIG)
    mfcc_mean = feats.mean(axis=0)  # 40-d
    x = np.concatenate([X_visual_test[i], mfcc_mean]).reshape(1, -1)
    # NOTE: early_fusion_MLP was fit with a StandardScaler that wasn't saved.
    # We approximate by using raw values; results will be biased low if scaler matters.
    pred = ef_model.predict(x)[0]
    if pred == y_test[i]: correct_ef += 1
ef_acc = correct_ef / N

# ---------------- print ----------------
print("\n" + "=" * 60)
print("BASELINE (clean test set, no noise)")
print("=" * 60)
print(f"Audio-only      : {audio_acc:.4f}  ({correct_audio}/{N})")
print(f"Visual-only     : {visual_acc:.4f}  ({correct_visual}/{N})")
print(f"Late Fusion 0.7 : {late_07_acc:.4f}  ({correct_late_07}/{N})")
print(f"Late Fusion 0.5 : {late_05_acc:.4f}  ({correct_late_05}/{N})")
print(f"Early Fusion MLP: {ef_acc:.4f}  ({correct_ef}/{N})  [note: scaler missing]")
print("=" * 60)

# save to file
np.save("baseline_results.npy", {
    "audio": audio_acc,
    "visual": visual_acc,
    "late_07": late_07_acc,
    "late_05": late_05_acc,
    "early_fusion": ef_acc,
    "P_audio": P_audio_all,
    "P_visual": P_visual_all,
    "y_test": y_test,
})
print("\nSaved baseline_results.npy")
