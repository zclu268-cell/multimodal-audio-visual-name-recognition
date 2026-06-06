import os
import cv2
import numpy as np
import librosa
import soundfile as sf

# ----------------------------------------------------
# 配置路径
# ----------------------------------------------------
current_script_directory = os.path.dirname(os.path.abspath(__file__))
raw_video_directory = os.path.join(current_script_directory, "data", "raw_data")
augmented_directory = os.path.join(current_script_directory, "data", "raw_data_augmented")
os.makedirs(augmented_directory, exist_ok=True)


# ----------------------------------------------------
# 音频增强函数
# ----------------------------------------------------
def add_white_noise(audio, strength=0.01):
    noise = np.random.randn(len(audio)) * strength
    return audio + noise

def add_gaussian_noise(audio, strength=0.01):
    noise = np.random.normal(0, strength, len(audio))
    return audio + noise

def add_pink_noise(audio, strength=0.01):
    rng = np.random.RandomState()
    uneven = len(audio) % 2
    fft_vals = rng.randn(len(audio)//2 + 1 + uneven) + 1j * rng.randn(len(audio)//2 + 1 + uneven)
    fft_vals = fft_vals / np.sqrt(np.arange(len(fft_vals)) + 1)
    pink = np.fft.irfft(fft_vals, n=len(audio))
    pink = pink / np.max(np.abs(pink))
    return audio + pink * strength

def time_stretch(audio, sr, rate=1.05):
    return librosa.effects.time_stretch(audio, rate=rate)


# ----------------------------------------------------
# 视觉增强函数
# ----------------------------------------------------
def adjust_brightness(frame, delta=20):
    frame = frame.astype(np.float32)
    frame += delta
    return np.clip(frame, 0, 255).astype(np.uint8)

def adjust_contrast(frame, scale=1.1):
    frame = frame.astype(np.float32) * scale
    return np.clip(frame, 0, 255).astype(np.uint8)

def translate(frame, x=2, y=2):
    h, w = frame.shape[:2]
    M = np.float32([[1, 0, x], [0, 1, y]])
    return cv2.warpAffine(frame, M, (w, h))

def blur(frame):
    return cv2.GaussianBlur(frame, (5, 5), 0)


# ----------------------------------------------------
# 处理整个视频（视觉增强）
# ----------------------------------------------------
def enhance_video(input_path, output_path, version):

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print("无法打开视频:", input_path)
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    temp_noaudio_video = output_path.replace(".mp4", "_temp_noaudio.mp4")

    writer = cv2.VideoWriter(
        temp_noaudio_video,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ======= 根据版本选择增强 =========
        if version == "v0":
            out = frame

        elif version == "v1":
            out = adjust_brightness(frame, 25)
            out = adjust_contrast(out, 1.1)
            out = translate(out, 2, 1)

        elif version == "v2":
            out = blur(frame)

        elif version == "v3":
            out = adjust_brightness(frame, -20)
            out = adjust_contrast(out, 0.9)

        else:
            out = frame

        writer.write(out)

    cap.release()
    writer.release()

    return temp_noaudio_video


# ----------------------------------------------------
# 处理音频增强（提取 → 增强 → 覆盖音轨）
# ----------------------------------------------------
def enhance_audio_and_merge(input_video, temp_video_noaudio, output_video, version):
    # 1. 提取音频到 wav
    extracted_audio = output_video.replace(".mp4", "_temp.wav")
    cmd_extract = f'ffmpeg -y -i "{input_video}" -q:a 0 -map a "{extracted_audio}"'
    os.system(cmd_extract)

    # 2. 加载音频
    audio, sr = librosa.load(extracted_audio, sr=16000)

    # 3. 增强音频
    if version == "v0":
        aug_audio = audio
    elif version == "v1":
        aug_audio = add_gaussian_noise(audio, 0.015)
    elif version == "v2":
        aug_audio = add_pink_noise(audio, 0.02)
    elif version == "v3":
        aug_audio = time_stretch(audio, sr, 1.03)
    else:
        aug_audio = audio

    # 4. 保存增强音频
    enhanced_audio = output_video.replace(".mp4", "_enh.wav")
    sf.write(enhanced_audio, aug_audio, sr)

    # 5. 合并增强视频 + 增强音频
    cmd_merge = (
        f'ffmpeg -y -i "{temp_video_noaudio}" -i "{enhanced_audio}" '
        f'-c:v copy -c:a aac -strict experimental "{output_video}"'
    )
    os.system(cmd_merge)

    # 删除临时文件
    os.remove(extracted_audio)
    os.remove(enhanced_audio)
    os.remove(temp_video_noaudio)


# ----------------------------------------------------
# 主处理流程
# ----------------------------------------------------
version_list = ["v0", "v1", "v2", "v3"]

for speaker in os.listdir(raw_video_directory):
    speaker_path = os.path.join(raw_video_directory, speaker)
    if not os.path.isdir(speaker_path):
        continue

    out_speaker_dir = os.path.join(augmented_directory, speaker)
    os.makedirs(out_speaker_dir, exist_ok=True)

    for video_file in os.listdir(speaker_path):
        if not video_file.endswith(".mp4"):
            continue

        input_video = os.path.join(speaker_path, video_file)
        base = video_file.replace(".mp4", "")

        for version in version_list:
            new_name = f"{base}_{version}.mp4"
            out_path = os.path.join(out_speaker_dir, new_name)

            print(f"[增强] {video_file} → {version}")

            # 第一步：增强画面（无音轨）
            temp_noaudio = enhance_video(input_video, out_path, version)

            # 第二步：增强音频并合并音轨
            enhance_audio_and_merge(input_video, temp_noaudio, out_path, version)


print("\n全部增强完成！增强数据保存在:", augmented_directory)
