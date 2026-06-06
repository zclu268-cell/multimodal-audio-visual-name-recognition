#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CMP6026A Coursework 1 - Speech Recognition"""

import os
import time
import numpy as np
import sounddevice as sd
import soundfile as sf
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder
import random
import glob


# 从 AV_002 导入训练用特征提取函数和参数
from A_002_feature_extraction import extract_mfcc_basic, extract_mfcc_advanced, FEATURE_CONFIG


# Configuration
SAMPLE_RATE = 16000
RECORD_SECONDS = 2.0
MODEL_PATHS = {
    "basic": "./models/speech_cnn_model_basic.keras",
    "advanced": "./models/speech_cnn_model_advanced.keras"
}
FEATURE_FOLDERS = {
    "basic": "features_basic",
    "advanced": "features_advanced"
}


# Model inference
def predict_name(file_path, mode="basic"):
    """Load model, extract features, pad, and predict Top-3"""
    model = load_model(MODEL_PATHS[mode])
    print()

    # 载入训练时保存的类别顺序
    classes_file = MODEL_PATHS[mode] + ".classes.npy"
    if os.path.exists(classes_file):
        classes = np.load(classes_file, allow_pickle=True)
        print(f"[INFO] Loaded classes from {classes_file}")
    else:
        classes = sorted(os.listdir(FEATURE_FOLDERS[mode]))
        print("[WARN] Classes file not found, inferred from folder names")

    encoder = LabelEncoder()
    encoder.fit(classes)

    # 统一提取特征函数（保持与训练一致）
    if mode == "basic":
        feats = extract_mfcc_basic(file_path, **FEATURE_CONFIG)
    else:
        feats = extract_mfcc_advanced(file_path, **FEATURE_CONFIG)

    feat_dim = feats.shape[1]
    input_shape = model.input_shape
    model_frames = input_shape[1]

    # 对齐帧长
    padded = np.zeros((1, model_frames, feat_dim, 1))
    length = min(feats.shape[0], model_frames)
    padded[0, :length, :, 0] = feats[:length, :]

    # 预测
    probs = model.predict(padded, verbose=0)[0]
    top3_idx = np.argsort(probs)[::-1][:3]
    top3_labels = encoder.classes_[top3_idx]
    top3_probs = probs[top3_idx]

    # 格式化输出
    result_text = f"Top-3 Predictions ({mode} mode):\n"
    for name, prob in zip(top3_labels, top3_probs):
        bar = "█" * int(prob * 40)
        result_text += f"{name:<10s} | {bar:<40s} | {prob*100:5.2f}%\n"

    return result_text


# Audio recording
def record_audio(filename="temp_record.wav"):
    """Record with progress bar"""
    progress_var.set(0)
    progress_bar.update()
    audio = np.empty((0, 1))
    chunk_size = int(SAMPLE_RATE * 0.1)
    total_chunks = int(RECORD_SECONDS / 0.1)

    messagebox.showinfo("Recording", "Recording will start. Please speak clearly.")
    stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1)
    stream.start()

    for i in range(total_chunks):
        chunk, _ = stream.read(chunk_size)
        audio = np.vstack([audio, chunk])
        progress_var.set((i + 1) / total_chunks * 100)
        progress_bar.update()
        time.sleep(0.1)

    stream.stop()
    sf.write(filename, audio, SAMPLE_RATE)
    messagebox.showinfo("Done", f"Recording complete: {filename}")


# GUI Logic
def start_demo():
    """Record and predict"""
    mode = mode_var.get()
    record_audio("temp_record.wav")
    result = predict_name("temp_record.wav", mode=mode)
    update_result_box(result)


def upload_and_recognize():
    """Upload a .wav file and predict"""
    mode = mode_var.get()
    file_path = filedialog.askopenfilename(
        title="Select a WAV file",
        filetypes=[("WAV files", "*.wav"), ("All files", "*.*")]
    )
    if not file_path:
        return
    result = predict_name(file_path, mode=mode)
    update_result_box(f"File: {os.path.basename(file_path)}\n\n{result}")


def update_result_box(text):
    """更新结果显示框"""
    text_box.config(state="normal")
    text_box.delete("1.0", tk.END)
    text_box.insert(tk.END, text)
    text_box.config(state="disabled")

def tester(mode="advanced", n=5):
    """
    随机从 data 文件夹中选择 n 个语音文件，进行模型预测验证。
    参数:
        mode (str): 使用 basic 或 advanced 模型
        n (int): 随机选择的文件数量
    """
    print(f"\n=== Tester started: {mode.upper()} mode, {n} random samples ===")
    all_wavs = glob.glob(os.path.join("data", "*", "*.wav"))
    if not all_wavs:
        print("未在 data/ 文件夹下找到音频文件。")
        return

    random.shuffle(all_wavs)
    test_files = all_wavs[:n]

    correct, total = 0, 0
    for file_path in test_files:
        speaker = os.path.basename(os.path.dirname(file_path))
        result = predict_name(file_path, mode=mode)
        print(f"\nFile: {os.path.basename(file_path)} | True: {speaker}")
        print(result)

        # 简单判断 top1 是否匹配真实说话人
        top1 = result.split("\n")[1].split()[0]
        if top1.lower() == speaker.lower():
            correct += 1
        total += 1

    acc = correct / total * 100
    print(f"\n=== Tester Finished | Accuracy (Top-1): {acc:.2f}% ===")

# GUI layout
# tester("advanced", n=50)

root = tk.Tk()
root.title("Speech Name Recognition Demo")
root.geometry("640x440")
# print()

frame = ttk.Frame(root, padding=20)
frame.pack(expand=True, fill="both")

ttk.Label(frame, text="Select Model Mode:", font=("Arial", 11)).pack(pady=(0, 5))
mode_var = tk.StringVar(value="advanced")
mode_menu = ttk.Combobox(
    frame, textvariable=mode_var, values=["basic", "advanced"],
    state="readonly", width=15
)
mode_menu.pack(pady=(0, 15))

record_button = ttk.Button(frame, text="Record and Recognize", command=start_demo)
record_button.pack(pady=5)
# print()

upload_button = ttk.Button(frame, text="Upload and Recognize", command=upload_and_recognize)
upload_button.pack(pady=5)

progress_var = tk.DoubleVar()
progress_bar = ttk.Progressbar(
    frame, variable=progress_var, maximum=100, length=300
)
progress_bar.pack(pady=(10, 15))
# print()

text_box = tk.Text(frame, height=10, width=70, wrap="word", font=("Consolas", 10))
text_box.pack(pady=10)
text_box.config(state="disabled")


# 调用示例（可注释掉以避免自动执行）
if __name__ == "__main__":
    # # 关闭 GUI 测试时可手动运行
    # tester("advanced", n=20)
    # print()

    root.mainloop()