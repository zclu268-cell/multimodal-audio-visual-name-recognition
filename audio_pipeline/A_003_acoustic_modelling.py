#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CMP6026A Coursework 1 - Speech Recognition"""

import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import soundfile as sf
import random
import librosa
from scipy import signal

input_feature_path = "../data/processed_audio_feature"
output_features_path = "../data/"

model_save_path = "../models"
pic_save_path = "../models/model_performance"
os.makedirs(model_save_path, exist_ok=True)
os.makedirs(pic_save_path, exist_ok=True)


# 导入统一的特征提取配置y

from A_002_feature_extraction import extract_mfcc_advanced, FEATURE_CONFIG

# Additive Noise Training 混合语音和噪声以生成指定信噪比的增强样本
# clean_file: 干净语音 wav 路径 noise_file: 噪声 wav 路径 snr_db: 目标信噪比（单位 dB）
def mix_with_noise(clean_file, noise_file, snr_db=10):
    s, sr = sf.read(clean_file)
    d, _ = sf.read(noise_file)
    if len(d) < len(s):
        d = np.tile(d, int(np.ceil(len(s)/len(d))))  # 噪声循环填充
    d = d[:len(s)]

    Ps = np.mean(s**2)
    Pn = np.mean(d**2)
    alpha = np.sqrt(Ps / (Pn * 10**(snr_db / 10)))  # 缩放噪声功率
    y = s + alpha * d
    return y, sr

# 随机生成噪音
# 白噪音生成
def add_white_noise(input_audio, noise_level):
    noise_audio = np.random.randn(len(input_audio))
    noisy_audio = input_audio + noise_level * noise_audio
    return noisy_audio

# 随机音量缩放（-6 dB 到 +6 dB）
def apply_random_volume(input_audio, min_gain_db=-6, max_gain_db=6):
    gain_db = np.random.uniform(min_gain_db, max_gain_db)
    gain_linear = 10 ** (gain_db / 20)
    return input_audio * gain_linear

# 随机速度变化（0.9× ～ 1.1×）
def apply_speed_change(input_audio, sample_rate, speed_factor=None):
    if speed_factor is None:
        speed_factor = np.random.uniform(0.9, 1.1)
    stretched_audio = librosa.effects.time_stretch(input_audio, rate=speed_factor)
    return stretched_audio

# 随机高通/低通滤波（模拟不同麦克风频响）
def apply_random_filter(input_audio, sample_rate):
    cutoff_frequency = np.random.uniform(200, 4000)
    filter_type = random.choice(["lowpass", "highpass"])

    filter_order = 5
    normalized_cutoff = cutoff_frequency / (sample_rate / 2)
    b_filter, a_filter = signal.butter(filter_order, normalized_cutoff, btype=filter_type)
    filtered_audio = signal.filtfilt(b_filter, a_filter, input_audio)
    return filtered_audio

# 小混响（reverb，模拟房间差异）
def apply_reverb(input_audio, decay_factor=0.3):
    impulse_response = np.zeros(8000)
    impulse_response[0] = 1
    impulse_response[4000] = decay_factor
    reverbed_audio = signal.fftconvolve(input_audio, impulse_response, mode="full")
    return reverbed_audio[:len(input_audio)]

# 一个组合增强函数（可直接用于训练）
def augment_audio_pipeline(input_audio, sample_rate):
    augmented_audio = input_audio.copy()

    # 随机白噪声
    if random.random() < 0.6:
        augmented_audio = add_white_noise(augmented_audio, noise_level=np.random.uniform(0.005, 0.03))

    # 随机音量变化
    if random.random() < 0.6:
        augmented_audio = apply_random_volume(augmented_audio)

    # 随机速度变化
    if random.random() < 0.5:
        augmented_audio = apply_speed_change(augmented_audio, sample_rate)

    # 随机滤波
    if random.random() < 0.6:
        augmented_audio = apply_random_filter(augmented_audio, sample_rate)

    # 随机混响
    if random.random() < 0.4:
        augmented_audio = apply_reverb(augmented_audio)

    return augmented_audio


# 载入特征矩阵和对应名字
def load_features(feature_path):
    """载入每个说话人目录下的特征矩阵和标签"""
    feature_list, label_list = [], []
    for speaker_name in sorted(os.listdir(feature_path)):
        speaker_folder = os.path.join(feature_path, speaker_name)
        if not os.path.isdir(speaker_folder):
            continue
        for file_name in os.listdir(speaker_folder):
            if file_name.endswith(".npy"):
                feature_matrix = np.load(os.path.join(speaker_folder, file_name))
                feature_list.append(feature_matrix)
                label_list.append(speaker_name)
    print(f"Loaded {len(feature_list)} samples from {len(set(label_list))} speakers.")
    return feature_list, label_list


# 统一每个特征矩阵的长度
def pad_feature_matrices(feature_list):
    """Pad 所有特征矩阵到相同时间长度"""
    max_frames = max(f.shape[0] for f in feature_list)
    feature_dim = feature_list[0].shape[1]
    padded_features = np.zeros((len(feature_list), max_frames, feature_dim))
    for i, feature_matrix in enumerate(feature_list):
        padded_features[i, :feature_matrix.shape[0], :] = feature_matrix
    return padded_features


# build CNN model: input-the shape of input data & how many classes need to identify
def build_cnn_model(input_shape, num_classes):
    model = tf.keras.Sequential([
        # get 32 kinds of feature; 3*3 matrix kernel;
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# 主函数：训练并评估模型 train and score the model
def train_speech_recognition_model(input_feature_path, model_save_path, pic_save_path, mode="advanced", augment_noise=False):
    print(f"\nStart Training: {mode.upper()} Mode")


    feature_dir = input_feature_path + f"_{mode}"
    feature_list, label_list = load_features(feature_dir)

    if augment_noise:
        print("\nNoise augmentation enabled.")
        noise_path = "temp_noisy.wav"  # the noise simple
        augmented_features, augmented_labels = [], []

        #
        # if augment_noise:
        #     augmented_audio = augment_audio_pipeline(original_audio, SAMPLE_RATE)
        #     noisy_feats = extract_mfcc_advanced_from_waveform(augmented_audio, **FEATURE_CONFIG)

        # 每个样本随机加噪声生成一个副本 add the noise to the feature
        for i, label in enumerate(label_list):
            base_wav = os.path.join("../data/processed_audio", label, os.path.splitext(os.listdir(os.path.join("../data/processed_audio", label))[0])[0] + ".wav")
            if os.path.exists(noise_path) and os.path.exists(base_wav):
                noisy_wav, sr = mix_with_noise(base_wav, noise_path, snr_db=random.choice([20, 10, 0])) # by random 20 10 0 dB
                # mix noisy_wav then extract the feature again
                temp_path = "temp_noisy.wav"
                sf.write(temp_path, noisy_wav, sr)
                # extract the feature again
                if mode == "advanced":
                    # noisy_feats = extract_mfcc_advanced(base_wav, **FEATURE_CONFIG)
                    noisy_feats = extract_mfcc_advanced(temp_path, **FEATURE_CONFIG)
                    augmented_features.append(noisy_feats)
                    augmented_labels.append(label)

        # 合并到原数据集中 add into the original dataset
        feature_list.extend(augmented_features)
        label_list.extend(augmented_labels)
        print(f"Added {len(augmented_features)} noisy samples for training.")

    # if augment_noise:
    #     print("\nNoise augmentation enabled (fixed version).")
    #
    #     augmented_features = []
    #     augmented_labels = []
    #
    #     for sample_index, (feature_matrix, speaker_label) in enumerate(zip(feature_list, label_list)):
    #
    #         # 找到该样本原始音频路径
    #         speaker_audio_directory = os.path.join("../data/processed_audio", speaker_label)
    #         all_wav_files = [f for f in os.listdir(speaker_audio_directory) if f.endswith(".wav")]
    #
    #         if len(all_wav_files) == 0:
    #             continue
    #
    #         # 取同名 wav 文件
    #         wav_file_name = os.path.splitext(os.path.basename(all_wav_files[0]))[0] + ".wav"
    #         wav_path = os.path.join(speaker_audio_directory, wav_file_name)
    #
    #         # 读取 waveform
    #         original_audio, sample_rate = librosa.load(wav_path, sr=FEATURE_CONFIG["sr"])
    #
    #         # ------------------------------------------------
    #         # Step 1：真正执行 waveform-level augmentation
    #         # ------------------------------------------------
    #         augmented_audio = augment_audio_pipeline(original_audio, sample_rate)
    #
    #         # ------------------------------------------------
    #         # Step 2：对增强后的 waveform 提取 MFCC（直接用 waveform）
    #         # ------------------------------------------------
    #         noisy_feature_matrix = extract_mfcc_advanced(
    #             augmented_audio,
    #             **FEATURE_CONFIG
    #         )
    #
    #         augmented_features.append(noisy_feature_matrix)
    #         augmented_labels.append(speaker_label)
    #
    #     # ------------------------------------------------
    #     # Step 3：合并增强样本
    #     # ------------------------------------------------
    #     feature_list.extend(augmented_features)
    #     label_list.extend(augmented_labels)
    #
    #     print(f"Added {len(augmented_features)} augmented samples for training.")

    # 对齐与维度扩展
    padded_features = pad_feature_matrices(feature_list)
    padded_features = np.expand_dims(padded_features, -1)
    print()

    # 标签编码 to get the target class to fit
    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(label_list)
    num_classes = len(label_encoder.classes_)

    # # 数据集划分 原本这里使用 train_test_split 进行全局随机划分 但这样有概率导致某些人名类别完全没被分到测试集
    # train_features, temp_features, train_labels, temp_labels = train_test_split(padded_features, encoded_labels, test_size=0.2, random_state=42)
    # val_features, test_features, val_labels, test_labels = train_test_split(temp_features, temp_labels, test_size=0.5, random_state=42)

    # todo
    # 因此改用 stratify=encoded_labels 做分层抽样，确保每个名字都有样本进入训练/验证/测试
    # 分层抽样 stratify: 确保每个名字都按比例出现在训练/验证/测试中
    train_features, temp_features, train_labels, temp_labels = train_test_split(
        padded_features, encoded_labels, test_size=0.3, random_state=42, stratify=encoded_labels
    )
    # 再从剩余样本中划分验证和测试，继续分层
    val_features, test_features, val_labels, test_labels = train_test_split(
        temp_features, temp_labels, test_size=0.5, random_state=42, stratify=temp_labels
    )

    # 构建 CNN 模型
    input_shape = train_features.shape[1:]
    cnn_model = build_cnn_model(input_shape, num_classes)
    cnn_model.summary()
    print()

    # 模型训练 model fit
    history = cnn_model.fit(
        train_features, train_labels,
        validation_data=(val_features, val_labels),
        epochs=25,
        batch_size=16,
        verbose=1
    )

    # 保存模型和类别映射 save model & classes mapping
    model_file = f"{model_save_path}/speech_cnn_model_{mode}.keras"
    cnn_model.save(model_file)
    np.save(model_file + ".classes.npy", label_encoder.classes_)
    print(f"Model saved to {model_file}")

    # 绘制训练曲线
    plt.figure(figsize=(6, 4))
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"CNN Model Accuracy ({mode})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{pic_save_path}/cnn_model_accuracy_{mode}.png", dpi=300)
    plt.show()
    # print()

    # 绘制 Loss 曲线
    plt.figure(figsize=(6, 4))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"CNN Model Loss ({mode})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{pic_save_path}/cnn_model_loss_{mode}.png", dpi=300)
    plt.show()

    # 测试集评估
    test_loss, test_accuracy = cnn_model.evaluate(test_features, test_labels)
    print(f"Test accuracy: {test_accuracy:.3f}")

    # 混淆矩阵
    predicted_labels = np.argmax(cnn_model.predict(test_features), axis=1)
    cm = confusion_matrix(test_labels, predicted_labels)

    all_classes = set(label_encoder.classes_)
    test_classes = set(label_encoder.inverse_transform(np.unique(test_labels)))
    missing_classes = all_classes - test_classes
    if missing_classes:
        print("以下类别在测试集中缺失：", missing_classes)
    else:
        print("所有类别均包含在测试集中。")

    # 绘制混淆矩阵
    plt.figure(figsize=(13, 10))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)
    disp.plot(cmap="viridis", colorbar=True)

    # 自动调整字体与旋转角度
    plt.setp(disp.ax_.get_xticklabels(), rotation=60, ha="right", rotation_mode="anchor", fontsize=8)
    plt.setp(disp.ax_.get_yticklabels(), fontsize=9)

    plt.title(f"Confusion Matrix – Speech Name Recognition ({mode})", fontsize=13)
    plt.xlabel("Predicted label", fontsize=11)
    plt.ylabel("True label", fontsize=11)

    plt.tight_layout()
    plt.savefig(f"{pic_save_path}/confusion_matrix_{mode}.png", dpi=300)
    plt.show()


# 运行入口
if __name__ == "__main__":
    # 可选择 basic 或 advanced 版本
    train_speech_recognition_model(input_feature_path, model_save_path, pic_save_path, "advanced", augment_noise=True)

