import os
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
import librosa

from audio_pipeline.A_005_audio_interface import load_audio_model
from audio_pipeline.A_002_feature_extraction import extract_mfcc_advanced, FEATURE_CONFIG
from AV_006_visual_interface import load_visual_model


def remap_audio_path(roi_path):
    parts = str(roi_path).replace("\\", "/").split("/")
    speaker_name = parts[-2]
    video_stem = parts[-1]
    return os.path.join(current_directory, "data", "processed_audio", speaker_name, video_stem + ".wav")


def add_gaussian_noise_to_wave(path, noise_std=0.02):
    """给测试集音频加噪音，不改变训练集"""
    y, sr = librosa.load(path, sr=16000)
    noise = np.random.normal(0.2, noise_std, len(y))
    y_noisy = y + noise
    return y_noisy, sr


def predict_audio_proba_batch(waveform_list):
    model, _ = load_audio_model()
    feature_list = [
        extract_mfcc_advanced(waveform, **FEATURE_CONFIG)
        for waveform in waveform_list
    ]

    feat_dim = feature_list[0].shape[1]
    model_frames = model.input_shape[1]
    padded = np.zeros((len(feature_list), model_frames, feat_dim, 1))

    for index, feats in enumerate(feature_list):
        length = min(feats.shape[0], model_frames)
        padded[index, :length, :, 0] = feats[:length]

    return model.predict(padded, verbose=0)


def predict_visual_proba_batch(visual_feature_matrix):
    model, _ = load_visual_model()
    x = visual_feature_matrix.reshape(-1, 64, 64, 1)
    return model.predict(x, verbose=0)

def add_noise_to_visual_feature(dct_vector, noise_std=0.02):
    """
    给视觉特征（4096维 Block-DCT 向量）加入轻微高斯噪声
    """
    noise = np.random.normal(0.02, noise_std, dct_vector.shape)
    return dct_vector + noise


# ===========================
# 加载测试数据
# ===========================
current_directory = os.path.dirname(os.path.abspath(__file__))
feature_directory = os.path.join(current_directory, "data", "visual_features")

X_test = np.load(os.path.join(feature_directory, "X_visual_test.npy"))
y_test = np.load(os.path.join(feature_directory, "y_visual_test.npy"))
path_test = np.load(os.path.join(feature_directory, "visual_test_paths.npy"))

print("Loaded test feature:", X_test.shape)
print("Loaded test labels:", y_test.shape)
print("Loaded test paths:", len(path_test))

# ===========================
# Late Fusion 函数
# ===========================
def late_fusion_proba(audio_probability_vector, visual_probability_vector, audio_weight=0.7):
    """
    audio_weight: 音频概率的权重，例如 0.7 表示 70% audio + 30% visual
    """
    visual_weight = 1.0 - audio_weight
    fused_probability_vector = (
        audio_weight * audio_probability_vector
        + visual_weight * visual_probability_vector
    )
    denominator = np.sum(fused_probability_vector, axis=-1, keepdims=True)
    fused_probability_vector = np.divide(
        fused_probability_vector,
        denominator,
        out=np.zeros_like(fused_probability_vector),
        where=denominator > 0,
    )
    return fused_probability_vector

# ===========================
# 逐个样本预测
# ===========================
audio_path_list = [remap_audio_path(p) for p in path_test]
noisy_waveform_list = [
    add_gaussian_noise_to_wave(audio_path, noise_std=0.02)[0]
    for audio_path in audio_path_list
]
noisy_visual_matrix = np.stack([
    add_noise_to_visual_feature(roi_vector, noise_std=0.02)
    for roi_vector in X_test
])

P_audio_all = predict_audio_proba_batch(noisy_waveform_list)
P_visual_all = predict_visual_proba_batch(noisy_visual_matrix)
P_fusion_all = late_fusion_proba(P_audio_all, P_visual_all, audio_weight=0.7)

pred_audio = np.argmax(P_audio_all, axis=1)
pred_visual = np.argmax(P_visual_all, axis=1)
pred_fusion = np.argmax(P_fusion_all, axis=1)

N = len(y_test)

audio_acc = np.mean(pred_audio == y_test)
visual_acc = np.mean(pred_visual == y_test)
fusion_acc = np.mean(pred_fusion == y_test)

print("\n======== Final Accuracy ========")
print("Audio Accuracy :", audio_acc)
print("Visual Accuracy:", visual_acc)
print("Fusion Accuracy:", fusion_acc)

# ===========================
# 绘制三柱图 (Bar Chart)
# ===========================
plt.figure(figsize=(8, 6))
methods = ["Audio", "Visual", "Fusion"]
accuracies = [audio_acc, visual_acc, fusion_acc]
colors = ["#5DA5DA", "#FAA43A", "#60BD68"]  # 蓝、橙、绿

plt.bar(methods, accuracies, color=colors)

plt.title("Performance Comparison: Audio vs Visual vs Fusion")
plt.ylabel("Accuracy")
plt.ylim(0, 1.0)

# 显示数值
for idx, acc in enumerate(accuracies):
    plt.text(idx, acc + 0.02, f"{acc:.2f}", ha="center", fontsize=12)

plt.tight_layout()
plt.savefig(os.path.join(current_directory, "fusion_bar_chart.png"), dpi=300)
plt.close()



# =========================================================
# 额外实验：不同音频权重下的融合性能（带误差条）
# =========================================================

print("\n===== Running Fusion Stability Test (Weight Sweeping + Error Bars) =====")

weight_list = np.linspace(0.1, 0.9, 9)   # 0.1, 0.2, ..., 0.9
fusion_mean = []   # 平均准确率
fusion_std = []    # 标准差
num_runs = 5       # 每个权重重复测试次数（不要改大避免运行过久）

fusion_runs_by_weight = {float(weight): [] for weight in weight_list}

for run_index in range(num_runs):
    print(f"noise run: {run_index + 1}/{num_runs}")
    noisy_waveform_list = [
        add_gaussian_noise_to_wave(audio_path, noise_std=0.02)[0]
        for audio_path in audio_path_list
    ]
    noisy_visual_matrix = np.stack([
        add_noise_to_visual_feature(roi_vector, noise_std=0.02)
        for roi_vector in X_test
    ])

    P_audio_run = predict_audio_proba_batch(noisy_waveform_list)
    P_visual_run = predict_visual_proba_batch(noisy_visual_matrix)

    for weight in weight_list:
        P_fused = late_fusion_proba(P_audio_run, P_visual_run, audio_weight=weight)
        pred = np.argmax(P_fused, axis=1)
        fusion_runs_by_weight[float(weight)].append(float(np.mean(pred == y_test)))

for weight in weight_list:
    repeated_acc = fusion_runs_by_weight[float(weight)]
    mean_acc = float(np.mean(repeated_acc))
    std_acc = float(np.std(repeated_acc))
    fusion_mean.append(mean_acc)
    fusion_std.append(std_acc)
    print(f"Audio weight {weight:.1f} -> mean={mean_acc:.3f}, std={std_acc:.3f}")


# =========================================================
# 绘制 —— Fusion Stability Error-Bar Plot
# =========================================================
plt.figure(figsize=(8, 6))

plt.errorbar(
    weight_list,
    fusion_mean,
    yerr=fusion_std,
    fmt='-o',
    capsize=5,
    elinewidth=2,
    markeredgewidth=2,
)

plt.title("Fusion Stability Across Audio Weights")
plt.xlabel("Audio Weight")
plt.ylabel("Fusion Accuracy")
plt.ylim(0, 1.0)
plt.grid(alpha=0.3)

# 可选：加数值标注
for w, m in zip(weight_list, fusion_mean):
    plt.text(w, m + 0.01, f"{m:.2f}", ha="center")

plt.tight_layout()
plt.savefig(os.path.join(current_directory, "fusion_stability_errorbar.png"), dpi=300)
plt.close()

print("\n===== Fusion Stability Test Completed =====\n")
