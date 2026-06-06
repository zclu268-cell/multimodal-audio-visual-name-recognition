#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CMP6026A Coursework 1 - Speech Recognition"""

import os
import numpy as np
import librosa
import matplotlib.pyplot as plt
import scipy

input_data_path = "../data/processed_audio"
output_features_path = "../data/processed_audio_feature"


# 通用特征配置参数 try to share to the model train script
FEATURE_CONFIG = {
    "sr": 16000,
    "winlen": 0.025,
    "winstep": 0.01,
    "n_mfcc": 13,
    "n_mels": 26,
    "pre_emph": 0.97
}

# Basic MFCC Extraction
def extract_mfcc_basic(file_path, sr=16000, n_mfcc=13, n_mels=26,
                       winlen=0.025, winstep=0.01):
    """
    Basic MFCC Extraction 提取基础版 MFCC 特征
    1️ 读取音频 → 2分帧加窗 → 3FFT 变换 → 4️ Mel 滤波器组 → 5对数压缩 → 6 DCT 得到 MFCC 系数
    """

    # 1. 读取音频文件
    y, sr = librosa.load(file_path, sr=sr)

    # 2. 设置帧长和步长
    n_fft = int(sr * winlen)
    hop_length = int(sr * winstep)

    # 3. 计算 Mel 功率谱（参数与训练保持一致）
    mel_spectrogram = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length,
        win_length=n_fft, n_mels=n_mels, center=True, power=2.0
    )

    # 4. 对数压缩 Log Compression
    log_mel = librosa.power_to_db(mel_spectrogram)

    # 5. DCT 提取 MFCC
    mfcc = librosa.feature.mfcc(S=log_mel, n_mfcc=n_mfcc)

    # 6. 特征归一化（CMVN）
    mfcc = (mfcc - np.mean(mfcc)) / (np.std(mfcc) + 1e-8)

    # 7. 转置 (帧数 × 特征维度)
    return mfcc.T


# Advanced MFCC Extraction
def extract_mfcc_advanced(file_path, sr=16000, n_mfcc=13, n_mels=26,
                          winlen=0.025, winstep=0.01, pre_emph=0.97):
    """
    Advanced MFCC Extraction 提取改进版 MFCC 特征
    include: 预加重 + 一阶差分 (Δ) + 二阶差分 (ΔΔ) + 能量项
    """
    # -----------------------------------
    # 0. 读取音频 / 直接使用 waveform
    # -----------------------------------
    if isinstance(file_path, str):
        y, sr = librosa.load(file_path, sr=sr)
    else:
        # waveform 输入
        y = np.array(file_path, dtype=np.float32)

    # # 1. 读取音频文件
    # y, sr = librosa.load(file_path, sr=sr)

    # 2. 去静音
    y, _ = librosa.effects.trim(y, top_db=40)

    # 3. 预加重（提升高频）Pre-emphasis make the high freq part more clear
    y = np.append(y[0], y[1:] - pre_emph * y[:-1])

    # 4. 设置分帧参数
    n_fft = int(sr * winlen)
    hop_length = int(sr * winstep)

    # 5. Mel 频率谱
    mel_spectrogram = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length,
        win_length=n_fft, n_mels=n_mels, center=True, power=2.0
    )

    # 6. 对数压缩
    log_mel = librosa.power_to_db(mel_spectrogram)

    # 7. MFCC + Δ + ΔΔ + Energy
    mfcc = librosa.feature.mfcc(S=log_mel, n_mfcc=n_mfcc)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    # *能量项 RMS（反映语音强度）
    energy = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length, center=True)


    # 对齐帧数（防止 energy 与 MFCC 长度不同）
    if energy.shape[1] != mfcc.shape[1]:
        energy = librosa.util.fix_length(energy, size=mfcc.shape[1], axis=1)

    # 拼接 [MFCC + Δ + ΔΔ + Energy]
    feats = np.vstack([mfcc, delta, delta2, energy])
    # todo 由于后面CNN直接学会从长度判断单词了 这里不拼energy 不然会间接暴露长度信息
    # feats = np.vstack([mfcc, delta, delta2])

    # 特征归一化（CMVN）
    feats = (feats - np.mean(feats)) / (np.std(feats) + 1e-8)
    return feats.T


# 批量处理全部数据
def process_all_data(input_path="data", save_path="features", mode="basic"):
    """批量提取全部语音数据的特征 Process all .wav files under data_path and save their MFCCs as .npy."""

    save_path = save_path + "_" + mode
    os.makedirs(save_path, exist_ok=True)
    total_files = 0

    print(f"\n开始批量特征提取... Mode: {mode.upper()}")

    for speaker in os.listdir(input_path):
        speaker_path = os.path.join(input_path, speaker)
        if not os.path.isdir(speaker_path):
            continue

        save_dir = os.path.join(save_path, speaker)
        os.makedirs(save_dir, exist_ok=True)

        for f in os.listdir(speaker_path):
            if not f.lower().endswith(".wav"):
                continue

            file_path = os.path.join(speaker_path, f)
            try:
                if mode == "basic":
                    cfg = FEATURE_CONFIG.copy()
                    cfg.pop("pre_emph", None)
                    feats = extract_mfcc_basic(file_path, **cfg)
                elif mode == "advanced":
                    feats = extract_mfcc_advanced(file_path, **FEATURE_CONFIG)
                else:
                    raise ValueError("Mode must be 'basic' or 'advanced'")

                save_name = os.path.splitext(f)[0] + ".npy"
                np.save(os.path.join(save_dir, save_name), feats)
                total_files += 1

                print(f"{speaker}/{f} → {save_name} | shape: {feats.shape}")

            except Exception as e:
                print(f"处理 {f} 时出错: {e}")

    print(f"\n特征提取完成，共处理 {total_files} 个文件。")
    print(f"所有特征已保存到文件夹: {os.path.abspath(save_path)}")


def visualize_mfcc(file_path, mode="basic"):
    """绘制指定语音的 MFCC 特征图，用于报告展示"""
    if mode == "basic":
        feats = extract_mfcc_basic(file_path)
    else:
        feats = extract_mfcc_advanced(file_path)

    plt.figure(figsize=(8, 4))
    librosa.display.specshow(feats.T, x_axis='time')

    cbar = plt.colorbar()
    cbar.set_label("MFCC Coefficient Intensity (Energy)", rotation=270, labelpad=15)

    plt.title(f"MFCC Feature Map ({mode})")
    plt.xlabel("Time (frames)")
    plt.ylabel("MFCC Coefficients")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # 切换模式：
    # basic  → 13维标准MFCC; advanced → 40维 (含 Δ, ΔΔ, 能量)
    # process_all_data(mode="basic")
    process_all_data(input_path=input_data_path, save_path=output_features_path, mode="advanced")

    # visualize_mfcc("data/Dominic/dominic_1.wav", mode="basic")
    # visualize_mfcc("data/Dominic/dominic_1.wav", mode="advanced")
