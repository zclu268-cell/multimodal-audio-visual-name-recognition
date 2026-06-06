# A_005_audio_interface.py
import os
from pathlib import Path
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder
import subprocess
import soundfile as sf
from scipy import signal
from scipy.fftpack import dct

# ======================================================
# 路径配置
# ======================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_DIR / "models" / "speech_cnn_model_advanced.keras"
CLASSES_PATH = Path(str(MODEL_PATH) + ".classes.npy")
FEATURE_FOLDER = PROJECT_DIR / "data" / "processed_audio_feature_advanced"
PROCESSED_AUDIO_FOLDER = PROJECT_DIR / "data" / "processed_audio"

FEATURE_CONFIG = {
    "sr": 16000,
    "winlen": 0.025,
    "winstep": 0.01,
    "n_mfcc": 13,
    "n_mels": 26,
    "pre_emph": 0.97,
}

# ======================================================
# 缓存（避免重复加载）
# ======================================================
_audio_model = None
_label_encoder = None


# ======================================================
# 模型加载
# ======================================================
def load_audio_model():
    global _audio_model, _label_encoder

    if _audio_model is None:
        print("[Audio] Loading advanced CNN model...")
        _audio_model = load_model(str(MODEL_PATH))

        # 载入类别文件
        if os.path.exists(CLASSES_PATH):
            classes = np.load(CLASSES_PATH, allow_pickle=True)
        else:
            classes = sorted(os.listdir(FEATURE_FOLDER))

        _label_encoder = LabelEncoder()
        _label_encoder.fit(classes)

        print("[Audio] Model loaded. Total classes =", len(_label_encoder.classes_))

    return _audio_model, _label_encoder


def _cached_feature_path(wav_path):
    """Return the matching offline .npy feature path for dataset audio."""
    try:
        resolved_path = Path(wav_path).resolve()
        relative_path = resolved_path.relative_to(PROCESSED_AUDIO_FOLDER.resolve())
    except (OSError, ValueError):
        return None

    return FEATURE_FOLDER / relative_path.with_suffix(".npy")


def _load_cached_features(wav_path):
    cache_path = _cached_feature_path(wav_path)
    if cache_path and cache_path.exists():
        return np.load(cache_path).astype(np.float32)
    return None


def _read_waveform(file_path, target_sr):
    waveform, source_sr = sf.read(str(file_path), dtype="float32", always_2d=False)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)

    if source_sr != target_sr:
        gcd = np.gcd(int(source_sr), int(target_sr))
        waveform = signal.resample_poly(
            waveform,
            up=int(target_sr // gcd),
            down=int(source_sr // gcd),
        ).astype(np.float32)

    return waveform.astype(np.float32), target_sr


def _trim_silence(waveform, top_db=40, frame_length=2048, hop_length=512):
    if waveform.size == 0:
        return waveform

    if waveform.size < frame_length:
        frame_rms = np.array([np.sqrt(np.mean(np.square(waveform)))])
        starts = np.array([0])
    else:
        starts = np.arange(0, waveform.size - frame_length + 1, hop_length)
        frame_rms = np.array([
            np.sqrt(np.mean(np.square(waveform[start:start + frame_length])))
            for start in starts
        ])

    peak_rms = float(frame_rms.max()) if frame_rms.size else 0.0
    if peak_rms <= 1e-8:
        return waveform

    threshold = peak_rms * (10.0 ** (-top_db / 20.0))
    active_indices = np.where(frame_rms >= threshold)[0]
    if active_indices.size == 0:
        return waveform

    start = int(starts[active_indices[0]])
    end = int(min(waveform.size, starts[active_indices[-1]] + frame_length))
    return waveform[start:end]


def _hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filterbank(sr, n_fft, n_mels):
    mel_points = np.linspace(_hz_to_mel(0), _hz_to_mel(sr / 2), n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    fft_bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    filters = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for mel_index in range(1, n_mels + 1):
        left, center, right = fft_bins[mel_index - 1:mel_index + 2]
        if center == left:
            center += 1
        if right == center:
            right += 1

        for bin_index in range(left, center):
            if 0 <= bin_index < filters.shape[1]:
                filters[mel_index - 1, bin_index] = (
                    (bin_index - left) / max(center - left, 1)
                )
        for bin_index in range(center, right):
            if 0 <= bin_index < filters.shape[1]:
                filters[mel_index - 1, bin_index] = (
                    (right - bin_index) / max(right - center, 1)
                )

    enorm = 2.0 / np.maximum(hz_points[2:n_mels + 2] - hz_points[:n_mels], 1e-8)
    filters *= enorm[:, np.newaxis]
    return filters


def _frame_waveform(waveform, frame_length, hop_length):
    padded = np.pad(waveform, (frame_length // 2, frame_length // 2), mode="constant")
    if padded.size < frame_length:
        padded = np.pad(padded, (0, frame_length - padded.size), mode="constant")

    frame_count = 1 + (padded.size - frame_length) // hop_length
    strides = (padded.strides[0] * hop_length, padded.strides[0])
    return np.lib.stride_tricks.as_strided(
        padded,
        shape=(frame_count, frame_length),
        strides=strides,
        writeable=False,
    )


def _delta(features, order=1, width=9):
    half_width = width // 2
    denominator = 2 * sum(i * i for i in range(1, half_width + 1))

    delta_features = features
    for _ in range(order):
        padded = np.pad(delta_features, ((0, 0), (half_width, half_width)), mode="edge")
        output = np.zeros_like(delta_features)
        for offset in range(1, half_width + 1):
            output += offset * (
                padded[:, half_width + offset:half_width + offset + features.shape[1]]
                - padded[:, half_width - offset:half_width - offset + features.shape[1]]
            )
        delta_features = output / denominator

    return delta_features


def _extract_mfcc_advanced_fast(file_path, sr=16000, n_mfcc=13, n_mels=26,
                                winlen=0.025, winstep=0.01, pre_emph=0.97):
    """Fast MFCC fallback that avoids the librosa runtime path that can hang."""
    waveform, sr = _read_waveform(file_path, sr)
    waveform = _trim_silence(waveform, top_db=40)
    if waveform.size == 0:
        waveform = np.zeros(int(sr * winlen), dtype=np.float32)

    waveform = np.append(waveform[0], waveform[1:] - pre_emph * waveform[:-1])

    n_fft = int(sr * winlen)
    hop_length = int(sr * winstep)
    frames = _frame_waveform(waveform, n_fft, hop_length)
    window = np.hanning(n_fft).astype(np.float32)
    power_spectrum = np.square(np.abs(np.fft.rfft(frames * window, n=n_fft)))

    mel_filters = _mel_filterbank(sr, n_fft, n_mels)
    mel_spectrogram = np.maximum(mel_filters @ power_spectrum.T, 1e-10)
    log_mel = 10.0 * np.log10(mel_spectrogram)
    log_mel = np.maximum(log_mel, log_mel.max() - 80.0)

    mfcc = dct(log_mel, type=2, axis=0, norm="ortho")[:n_mfcc]
    delta = _delta(mfcc)
    delta2 = _delta(mfcc, order=2)
    energy = np.sqrt(np.mean(np.square(frames), axis=1, keepdims=True)).T

    if energy.shape[1] != mfcc.shape[1]:
        target = mfcc.shape[1]
        if energy.shape[1] < target:
            energy = np.pad(energy, ((0, 0), (0, target - energy.shape[1])), mode="edge")
        else:
            energy = energy[:, :target]

    feats = np.vstack([mfcc, delta, delta2, energy]).astype(np.float32)
    feats = (feats - np.mean(feats)) / (np.std(feats) + 1e-8)
    return feats.T.astype(np.float32)


def extract_audio_features_for_prediction(wav_path):
    cached_features = _load_cached_features(wav_path)
    if cached_features is not None:
        return cached_features
    return _extract_mfcc_advanced_fast(wav_path, **FEATURE_CONFIG)


# ======================================================
# 提取概率向量（Late Fusion 用）
# ======================================================
def predict_audio_proba(wav_path):
    """
    返回 softmax 概率向量 (shape = [20])
    """
    model, encoder = load_audio_model()

    # 提取特征
    feats = extract_audio_features_for_prediction(wav_path)

    feat_dim = feats.shape[1]
    model_frames = model.input_shape[1]

    padded = np.zeros((1, model_frames, feat_dim, 1), dtype=np.float32)
    length = min(feats.shape[0], model_frames)
    padded[0, :length, :, 0] = feats[:length]

    proba = model.predict(padded, verbose=0)[0]
    return proba  # shape: (20,)


# ======================================================
# Top1 / Top3 预测接口
# ======================================================
def predict_audio_topk(wav_path, k=3):
    """
    返回：
        top1_name, top3_list
        其中 top3_list = [(name, prob), ...]
    """
    proba = predict_audio_proba(wav_path)
    model, encoder = load_audio_model()

    top_idx = np.argsort(proba)[::-1][:k]
    top_labels = encoder.classes_[top_idx]
    top_probs = proba[top_idx]

    top3_list = [(name, float(prob)) for name, prob in zip(top_labels, top_probs)]
    top1_name = top3_list[0][0]

    return top1_name, top3_list


# ======================================================
# 测试函数（可选）
# ======================================================
def quick_test(file_path="temp_noisy.wav"):
    """快速测试接口"""
    sample = file_path
    if not os.path.exists(sample):
        print("[WARN] temp_noisy.wav not found")
        return

    top1, top3 = predict_audio_topk(sample)
    print("\n=== Audio Prediction Test ===")
    print("Top-1:", top1)
    print("Top-3:", top3)

def external_video_check(video_path, label=""):
    record_path = f"./data_tmp/{label}.wav"
    ffmpeg_command_list = [
        "ffmpeg",
        "-y",
        "-i", video_path,
        "-ac", "1",
        "-ar", "16000",
        "-vn",
        record_path
    ]

    process_result = subprocess.run(ffmpeg_command_list,
                                    stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE,
                                    text=True)

    top1, top3 = predict_audio_topk(record_path)
    print("\n=== Audio Prediction Test ===")
    print("True:", label)
    print("Top-1:", top1)
    print("Top-3:", top3)
    return top1, top3

if __name__ == "__main__":
    # quick_test()
    # quick_test("../data/processed_audio/Jess/jess_1.wav")
    # quick_test("../data/processed_audio/Emma/emma_1.wav")
    # quick_test("../data/processed_audio/Sivaprasath/sivaprasath_1.wav")

    # external_video_path = "../data/external_videos/Emma_external_1.mp4"
    # external_video_check(external_video_path, "Emma")
    #
    # external_video_path = "../data/external_videos/Ahmed_external_1.mp4"
    # external_video_check(external_video_path, "Ahmed")

    speaker_directory = "../data/external_videos"
    video_file_list = sorted(os.listdir(speaker_directory))
    video_num = len(video_file_list)
    true_num = 0

    for video_name in video_file_list:
        # print(video_name)
        # print(video_name.split('.')[0])
        external_video_path = f"../data/external_videos/{video_name}"
        top1, _ = external_video_check(external_video_path, label=video_name.split('.')[0].lower())
        if video_name.split('.')[0].lower() == top1.lower():
            true_num += 1
        # print(f"True Label: {}")
    else:
        print(f"External video Top1 acc: {true_num}/{video_num} ratio: {true_num/video_num}")
