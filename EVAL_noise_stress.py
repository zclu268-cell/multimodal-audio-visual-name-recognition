"""
EVAL_noise_stress.py
====================
Audio-noise stress test: how do audio-only / visual-only / late-fusion behave
as we add increasing Gaussian noise to the test audio (visual is left clean,
which mirrors a realistic scenario where the room got noisier but the camera
is fine).

Compares baseline visual model vs optimized v2 visual model on the v2 test
split, so the audio side of the comparison is held constant.
"""
import os, sys, json
import numpy as np
import warnings, joblib
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

PROJ = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJ)
sys.path.insert(0, PROJ)

import librosa
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from audio_pipeline.A_005_audio_interface import predict_audio_proba

def remap_audio(stored):
    parts = stored.replace("\\", "/").split("/")
    return os.path.join("data", "processed_audio", parts[-2], parts[-1] + ".wav")

# Load test set + visual proba (already computed in EVAL_optimized run)
X_te = np.load("data/visual_features_v2/X_visual_v2_test.npy")
y_te = np.load("data/visual_features_v2/y_visual_v2_test.npy")
paths_te = np.load("data/visual_features_v2/paths_visual_v2_test.npy")

scaler_v = joblib.load("models/visual_scaler_v2.pkl")
visual_clf = joblib.load("models/visual_v2_best.pkl")
P_visual_te = visual_clf.predict_proba(scaler_v.transform(X_te))

# Audio noise sweep
NOISE_LEVELS = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20]
N_RUNS = 3   # repeat for std bars
RNG = np.random.default_rng(42)

results = {n: {"audio": [], "fusion_03": [], "fusion_05": [], "fusion_07": []}
           for n in NOISE_LEVELS}

# preload waveforms once
print("Loading waveforms ...")
waves = []
for p in paths_te:
    y_wav, sr = librosa.load(remap_audio(p), sr=16000)
    waves.append(y_wav)

print(f"Sweeping {len(NOISE_LEVELS)} noise levels x {N_RUNS} runs ...")
for noise_std in NOISE_LEVELS:
    for run in range(N_RUNS):
        # build noisy audio probabilities
        P_audio_noisy = []
        for w in waves:
            noisy = w + RNG.normal(0.0, noise_std, len(w))
            P_audio_noisy.append(predict_audio_proba(noisy))
        P_audio_noisy = np.stack(P_audio_noisy, axis=0)

        # accuracies
        acc_a = accuracy_score(y_te, P_audio_noisy.argmax(axis=1))
        acc_03 = accuracy_score(y_te, (0.3*P_audio_noisy + 0.7*P_visual_te).argmax(axis=1))
        acc_05 = accuracy_score(y_te, (0.5*P_audio_noisy + 0.5*P_visual_te).argmax(axis=1))
        acc_07 = accuracy_score(y_te, (0.7*P_audio_noisy + 0.3*P_visual_te).argmax(axis=1))
        results[noise_std]["audio"].append(acc_a)
        results[noise_std]["fusion_03"].append(acc_03)
        results[noise_std]["fusion_05"].append(acc_05)
        results[noise_std]["fusion_07"].append(acc_07)
    a_mu = np.mean(results[noise_std]["audio"])
    f3 = np.mean(results[noise_std]["fusion_03"])
    f5 = np.mean(results[noise_std]["fusion_05"])
    f7 = np.mean(results[noise_std]["fusion_07"])
    print(f"  noise={noise_std:.3f}  audio={a_mu:.3f}  "
          f"fusion(0.3)={f3:.3f}  fusion(0.5)={f5:.3f}  fusion(0.7)={f7:.3f}")

# Save & plot
def stat(key, k):
    vals = [results[n][k] for n in NOISE_LEVELS]
    return np.array([np.mean(v) for v in vals]), np.array([np.std(v) for v in vals])

fig, ax = plt.subplots(figsize=(10, 6))
for label, key, color in [("Audio-only",      "audio",     "#E74C3C"),
                          ("Late fusion w=0.3", "fusion_03", "#27AE60"),
                          ("Late fusion w=0.5", "fusion_05", "#2980B9"),
                          ("Late fusion w=0.7", "fusion_07", "#8E44AD")]:
    mu, sd = stat(NOISE_LEVELS, key)
    ax.errorbar(NOISE_LEVELS, mu, yerr=sd, fmt="o-", capsize=4,
                label=label, color=color, linewidth=2)

# visual-only is constant (no audio noise affects it) — show as horizontal
visual_acc = accuracy_score(y_te, P_visual_te.argmax(axis=1))
ax.axhline(visual_acc, ls="--", color="#444", linewidth=1.5,
           label=f"Visual-only ({visual_acc:.3f})")

ax.set_xlabel("Audio noise σ (Gaussian on waveform)")
ax.set_ylabel("Test accuracy")
ax.set_title("Noise-robustness: Audio vs Late Fusion (optimized visual)")
ax.set_ylim(0.0, 1.05)
ax.legend(loc="lower left")
ax.grid(alpha=0.3)
plt.tight_layout()
os.makedirs("figure", exist_ok=True)
plt.savefig("figure/noise_robustness_optimized.png", dpi=150)
plt.close()

with open("results_noise_stress.json", "w") as f:
    json.dump({
        "noise_levels": NOISE_LEVELS,
        "visual_only_const": float(visual_acc),
        "results": {str(n): {k: list(map(float, v)) for k, v in res.items()}
                    for n, res in results.items()},
    }, f, indent=2)

print("\nSaved figure/noise_robustness_optimized.png")
print("Saved results_noise_stress.json")
