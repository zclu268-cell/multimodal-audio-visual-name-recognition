#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AV_009_late_fusion_demo.py

随机抽取若干视频，对 Audio / Visual / Late Fusion 分别做：
- Top-1 / Top-3 准确率统计
- Confusion Matrix 可视化

需要：
- audio_pipeline/A_005_audio_interface.py 里提供 predict_audio_proba()
- AV_003_extract_ROI_Harr_DNN.py 里提供 detect_face_haar / detect_face_dnn / compute_mouth_roi / resize_mouth_roi
- 已训练好的视觉分类器（sklearn，带 predict_proba 接口）
"""

import os
import random
import numpy as np
import cv2 as cv
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from audio_pipeline.A_005_audio_interface import predict_audio_proba
from AV_003_extract_ROI_Harr_DNN import (
    detect_face_haar,
    detect_face_dnn,
    compute_mouth_roi,
    resize_mouth_roi,
)

# ============================================================
# 路径与全局配置
# ============================================================



current_directory = os.path.dirname(os.path.abspath(__file__))

# 原始视频、处理后音频
raw_video_root_directory = os.path.join(current_directory, "data", "raw_data")
processed_audio_root_directory = os.path.join(current_directory, "data", "processed_audio")

# 视觉模型路径（如果你另存到了别的地方，在这里改）
visual_model_path = os.path.join(current_directory, "models", "visual_v2_best.pkl")
visual_scaler_path = os.path.join(current_directory, "models", "visual_scaler_v2.pkl")


# 混淆矩阵输出目录
hist_directory = os.path.join(current_directory, "data", "hist")

# 视频后缀
video_extension_tuple = (".mp4", ".mov", ".avi", ".mkv")

# Late Fusion 权重（Audio:Visual = 0.7:0.3）
audio_weight = 0.7
visual_weight = 0.3

# 统一标签顺序（按字母排序，与你 CW1 的训练方式一致）
label_list = [
    "Ahmed",
    "Amber",
    "Charlie",
    "Christopher",
    "Dominic",
    "Emad",
    "Emma",
    "Hannah",
    "Imogen",
    "Jess",
    "Josh",
    "Joshua",
    "Kailong",
    "Kira",
    "Manwel",
    "Mateusz",
    "Ngozi",
    "Riley",
    "Sivaprasath",
    "Zack",
]
label_to_index = {speaker_name: index for index, speaker_name in enumerate(label_list)}

# ============================================================
# 对齐 Audio / Visual 概率向量的辅助函数
# ============================================================

# Audio classes：直接从 CW1 的 classes.npy 读出来，这样不怕顺序不一致
audio_classes_path = os.path.join(
    current_directory,
    "models",
    "speech_cnn_model_advanced.keras.classes.npy",
)
if os.path.exists(audio_classes_path):
    audio_classes_array = np.load(audio_classes_path, allow_pickle=True)
    audio_class_to_index = {
        str(class_name): class_index
        for class_index, class_name in enumerate(audio_classes_array)
    }
else:
    audio_classes_array = None
    audio_class_to_index = {}
    print("[WARN] audio classes.npy not found; assuming audio probabilities use label_list order.")

# Visual 模型加载
visual_classifier = joblib.load(visual_model_path)
visual_scaler = joblib.load(visual_scaler_path)
visual_classes_array = visual_classifier.classes_
visual_class_to_index = {
    str(class_name): class_index
    for class_index, class_name in enumerate(visual_classes_array)
}


def realign_probability_vector(
    original_probability_vector,
    source_class_to_index_dictionary,
    global_label_sequence,
):
    """将概率向量按 global_label_sequence 重新排一次序"""
    aligned_probability_vector = np.zeros(len(global_label_sequence), dtype=float)

    for global_index, class_name in enumerate(global_label_sequence):
        if class_name in source_class_to_index_dictionary:
            original_index = source_class_to_index_dictionary[class_name]
        elif str(global_index) in source_class_to_index_dictionary:
            original_index = source_class_to_index_dictionary[str(global_index)]
        else:
            continue

        if original_index < len(original_probability_vector):
            aligned_probability_vector[global_index] = float(
                original_probability_vector[original_index]
            )

    probability_sum = aligned_probability_vector.sum()
    if probability_sum > 0:
        aligned_probability_vector /= probability_sum

    return aligned_probability_vector


# ============================================================
# Visual features: ROI + 64x64 + v2 block-DCT mean/std pooling
# ============================================================

K_LOW_FREQ_PER_BLOCK = 15
DROP_DC = True
BLOCK_SIZE = 8


def make_zigzag(block_size=8):
    order = []
    for diagonal_sum in range(2 * block_size - 1):
        if diagonal_sum % 2 == 0:
            for row in range(diagonal_sum + 1):
                col = diagonal_sum - row
                if row < block_size and col < block_size:
                    order.append((col, row))
        else:
            for row in range(diagonal_sum + 1):
                col = diagonal_sum - row
                if row < block_size and col < block_size:
                    order.append((row, col))
    return order


ZIGZAG = make_zigzag(BLOCK_SIZE)
START = 1 if DROP_DC else 0
KEEP_IDX = [
    row * BLOCK_SIZE + col
    for row, col in ZIGZAG[START:START + K_LOW_FREQ_PER_BLOCK]
]
PER_FRAME_DIM = len(KEEP_IDX) * 64


def compute_block_dct_lowfreq_feature(resized_roi_image):
    gray_image = cv.cvtColor(resized_roi_image, cv.COLOR_BGR2GRAY)
    float_image = np.float32(gray_image) / 255.0
    feature_vector = np.empty(PER_FRAME_DIM, dtype=np.float32)
    offset = 0

    height, width = gray_image.shape
    for y in range(0, height, BLOCK_SIZE):
        for x in range(0, width, BLOCK_SIZE):
            block = float_image[y:y + BLOCK_SIZE, x:x + BLOCK_SIZE]
            dct_block = cv.dct(block).flatten()
            feature_vector[offset:offset + len(KEEP_IDX)] = dct_block[KEEP_IDX]
            offset += len(KEEP_IDX)

    return feature_vector


def predict_visual_proba(video_path, max_frames=60, target_size=64):
    """
    从原始视频路径直接得到视觉概率向量（长度 = len(label_list)）
    """
    video_capture = cv.VideoCapture(video_path)
    total_frame_count = int(video_capture.get(cv.CAP_PROP_FRAME_COUNT))

    if total_frame_count <= 0:
        video_capture.release()
        return None

    sample_frame_indices = np.linspace(
        0, total_frame_count - 1, num=min(max_frames, total_frame_count)
    ).astype(int)

    feature_list = []

    for frame_index in sample_frame_indices:
        video_capture.set(cv.CAP_PROP_POS_FRAMES, frame_index)
        success_flag, frame_image = video_capture.read()
        if not success_flag:
            continue

        # 先 Haar，失败再 DNN
        face_rectangle = detect_face_haar(frame_image)
        if face_rectangle is None:
            face_rectangle = detect_face_dnn(frame_image)

        if face_rectangle is None:
            continue

        mouth_roi_image = compute_mouth_roi(frame_image, face_rectangle)
        resized_roi_image = resize_mouth_roi(mouth_roi_image, target_size=target_size)

        feature_vector = compute_block_dct_lowfreq_feature(resized_roi_image)
        feature_list.append(feature_vector)

    video_capture.release()

    if len(feature_list) == 0:
        return None

    feature_matrix = np.stack(feature_list, axis=0)
    mean_feature_vector = feature_matrix.mean(axis=0)
    std_feature_vector = feature_matrix.std(axis=0)
    video_feature_vector = np.concatenate(
        [mean_feature_vector, std_feature_vector]
    ).reshape(1, -1)

    scaled_feature_vector = visual_scaler.transform(video_feature_vector)
    raw_probability_vector = visual_classifier.predict_proba(scaled_feature_vector)[0]

    aligned_probability_vector = realign_probability_vector(
        raw_probability_vector, visual_class_to_index, label_list
    )

    return aligned_probability_vector


# ============================================================
# Late Fusion
# ============================================================

def fuse_modalities(
    audio_probability_vector,
    visual_probability_vector,
    audio_weight_value=0.7,
    visual_weight_value=0.3,
):
    if audio_probability_vector is None and visual_probability_vector is None:
        return None

    if audio_probability_vector is None:
        fused_probability_vector = visual_probability_vector.copy()
    elif visual_probability_vector is None:
        fused_probability_vector = audio_probability_vector.copy()
    else:
        fused_probability_vector = (
            audio_weight_value * audio_probability_vector
            + visual_weight_value * visual_probability_vector
        )

    probability_sum = fused_probability_vector.sum()
    if probability_sum > 0:
        fused_probability_vector /= probability_sum

    return fused_probability_vector


def get_top_k_indices(probability_vector, top_k=3):
    sorted_indices = np.argsort(probability_vector)[::-1]
    return sorted_indices[:top_k]


# ============================================================
# Confusion Matrix 可视化
# ============================================================

def plot_confusion_matrix(
    true_label_list,
    predicted_label_list,
    title_text,
    save_filename,
    label_sequence,
):
    matrix = confusion_matrix(true_label_list, predicted_label_list, labels=list(range(len(label_sequence))))

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        matrix,
        annot=False,
        fmt="d",
        cmap="Blues",
        xticklabels=label_sequence,
        yticklabels=label_sequence,
    )
    plt.title(title_text)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()

    os.makedirs(hist_directory, exist_ok=True)
    save_path = os.path.join(hist_directory, save_filename)
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"[OK] Saved confusion matrix: {save_path}")


# ============================================================
# 主评估流程
# ============================================================

def run_late_fusion_evaluation(num_samples=40):
    # --------------------------------------------------------
    # 收集全部视频列表
    # --------------------------------------------------------
    all_video_records = []

    for speaker_name in label_list:
        speaker_directory = os.path.join(raw_video_root_directory, speaker_name)
        if not os.path.isdir(speaker_directory):
            continue

        for file_name in os.listdir(speaker_directory):
            if not file_name.lower().endswith(video_extension_tuple):
                continue
            video_path = os.path.join(speaker_directory, file_name)
            all_video_records.append((speaker_name, video_path))

    if len(all_video_records) == 0:
        print("[ERROR] No videos found under data/raw_data.")
        return

    random.shuffle(all_video_records)
    if num_samples > len(all_video_records):
        num_samples = len(all_video_records)

    selected_records = all_video_records[:num_samples]

    # --------------------------------------------------------
    # 统计变量
    # --------------------------------------------------------
    audio_top1_correct = 0
    audio_top3_correct = 0
    audio_total_count = 0

    visual_top1_correct = 0
    visual_top3_correct = 0
    visual_total_count = 0

    fusion_top1_correct = 0
    fusion_top3_correct = 0
    fusion_total_count = 0

    true_labels_audio = []
    predicted_labels_audio = []

    true_labels_visual = []
    predicted_labels_visual = []

    true_labels_fusion = []
    predicted_labels_fusion = []

    # --------------------------------------------------------
    # 循环评估
    # --------------------------------------------------------
    for record_index, (speaker_name, video_path) in enumerate(selected_records, start=1):
        true_index = label_to_index[speaker_name]
        video_file_name = os.path.basename(video_path)
        video_stem, _ = os.path.splitext(video_file_name)

        # 对应音频路径
        audio_wav_path = os.path.join(
            processed_audio_root_directory, speaker_name, f"{video_stem}.wav"
        )

        print(f"\n[{record_index}/{num_samples}] {speaker_name} | {video_file_name}")

        # ----------------- Audio -----------------
        aligned_audio_probability = None
        if os.path.exists(audio_wav_path):
            raw_audio_probability = predict_audio_proba(audio_wav_path)

            if audio_classes_array is not None:
                aligned_audio_probability = realign_probability_vector(
                    raw_audio_probability, audio_class_to_index, label_list
                )
            else:
                aligned_audio_probability = raw_audio_probability

            audio_top_indices = get_top_k_indices(aligned_audio_probability, top_k=3)
            audio_top1_index = int(audio_top_indices[0])

            print("  Audio  Top-3:", [
                f"{label_list[index]}({aligned_audio_probability[index]:.2f})"
                for index in audio_top_indices
            ])

            audio_total_count += 1
            true_labels_audio.append(true_index)
            predicted_labels_audio.append(audio_top1_index)

            if audio_top1_index == true_index:
                audio_top1_correct += 1
            if true_index in audio_top_indices:
                audio_top3_correct += 1
        else:
            print(f"  [WARN] Audio file not found: {audio_wav_path}")

        # ----------------- Visual -----------------
        aligned_visual_probability = predict_visual_proba(video_path)

        if aligned_visual_probability is not None:
            visual_top_indices = get_top_k_indices(aligned_visual_probability, top_k=3)
            visual_top1_index = int(visual_top_indices[0])

            print("  Visual Top-3:", [
                f"{label_list[index]}({aligned_visual_probability[index]:.2f})"
                for index in visual_top_indices
            ])

            visual_total_count += 1
            true_labels_visual.append(true_index)
            predicted_labels_visual.append(visual_top1_index)

            if visual_top1_index == true_index:
                visual_top1_correct += 1
            if true_index in visual_top_indices:
                visual_top3_correct += 1
        else:
            print("  [WARN] Visual ROI / classifier failed, skip visual for this sample.")

        # ----------------- Fusion -----------------
        fused_probability = fuse_modalities(
            aligned_audio_probability,
            aligned_visual_probability,
            audio_weight_value=audio_weight,
            visual_weight_value=visual_weight,
        )

        if fused_probability is not None:
            fusion_top_indices = get_top_k_indices(fused_probability, top_k=3)
            fusion_top1_index = int(fusion_top_indices[0])

            print("  Fusion Top-3:", [
                f"{label_list[index]}({fused_probability[index]:.2f})"
                for index in fusion_top_indices
            ])

            fusion_total_count += 1
            true_labels_fusion.append(true_index)
            predicted_labels_fusion.append(fusion_top1_index)

            if fusion_top1_index == true_index:
                fusion_top1_correct += 1
            if true_index in fusion_top_indices:
                fusion_top3_correct += 1
        else:
            print("  [WARN] Fusion failed (no valid audio/visual prob).")

    # --------------------------------------------------------
    # 计算准确率
    # --------------------------------------------------------
    def safe_accuracy(correct_count, total_count):
        return (correct_count / total_count) if total_count > 0 else 0.0

    audio_top1_accuracy = safe_accuracy(audio_top1_correct, audio_total_count)
    audio_top3_accuracy = safe_accuracy(audio_top3_correct, audio_total_count)

    visual_top1_accuracy = safe_accuracy(visual_top1_correct, visual_total_count)
    visual_top3_accuracy = safe_accuracy(visual_top3_correct, visual_total_count)

    fusion_top1_accuracy = safe_accuracy(fusion_top1_correct, fusion_total_count)
    fusion_top3_accuracy = safe_accuracy(fusion_top3_correct, fusion_total_count)

    print("\n================= Summary =================")
    print(f"Audio  Top-1: {audio_top1_accuracy:.3f} ({audio_top1_correct}/{audio_total_count})")
    print(f"Audio  Top-3: {audio_top3_accuracy:.3f} ({audio_top3_correct}/{audio_total_count})")
    print("-------------------------------------------")
    print(f"Visual Top-1: {visual_top1_accuracy:.3f} ({visual_top1_correct}/{visual_total_count})")
    print(f"Visual Top-3: {visual_top3_accuracy:.3f} ({visual_top3_correct}/{visual_total_count})")
    print("-------------------------------------------")
    print(f"Fusion Top-1: {fusion_top1_accuracy:.3f} ({fusion_top1_correct}/{fusion_total_count})")
    print(f"Fusion Top-3: {fusion_top3_accuracy:.3f} ({fusion_top3_correct}/{fusion_total_count})")
    print("===========================================\n")

    # --------------------------------------------------------
    # 混淆矩阵
    # --------------------------------------------------------
    if audio_total_count > 0:
        plot_confusion_matrix(
            true_labels_audio,
            predicted_labels_audio,
            "Audio Confusion Matrix",
            "cm_audio.png",
            label_list,
        )

    if visual_total_count > 0:
        plot_confusion_matrix(
            true_labels_visual,
            predicted_labels_visual,
            "Visual Confusion Matrix",
            "cm_visual.png",
            label_list,
        )

    if fusion_total_count > 0:
        plot_confusion_matrix(
            true_labels_fusion,
            predicted_labels_fusion,
            "Fusion Confusion Matrix",
            "cm_fusion.png",
            label_list,
        )


# ============================================================
# main
# ============================================================

if __name__ == "__main__":
    # 随机抽 40 个视频，你可以自己改
    run_late_fusion_evaluation(num_samples=40)
