import os
import cv2 as cv
import subprocess
import json

# 用户定义：20个合法的名字列表
valid_name_list = [
    "Ahmed", "Amber", "Charlie", "Christopher", "Dominic",
    "Emad", "Emma", "Hannah", "Imogen", "Jess",
    "Josh", "Joshua", "Kailong", "Kira", "Manwel",
    "Mateusz", "Ngozi", "Riley", "Sivaprasath", "Zack"
]

# valid_name_list = [
#     "Ngozi"
# ]

# 数据根目录（你需要改成自己的路径）
root_data_directory = r"data/raw_data"

# 检查目录是否正确
folder_list = sorted([name for name in os.listdir(root_data_directory) if os.path.isdir(os.path.join(root_data_directory, name))])

print("—— 检查文件夹命名 ——")
missing_folders = []
extra_folders = []

for valid_name in valid_name_list:
    if valid_name not in folder_list:
        missing_folders.append(valid_name)

for folder_name in folder_list:
    if folder_name not in valid_name_list:
        extra_folders.append(folder_name)

print("缺少的文件夹：", missing_folders if missing_folders else "无")
print("多余/拼写错误的文件夹：", extra_folders if extra_folders else "无")
print()

# —— 处理重命名 —— #
print("—— 开始重命名视频 ——")

for speaker_name in folder_list:
    speaker_directory = os.path.join(root_data_directory, speaker_name)
    speaker_lowercase = speaker_name.lower()

    video_file_list = sorted(os.listdir(speaker_directory))
    video_index = 1

    for filename in video_file_list:
        file_path = os.path.join(speaker_directory, filename)

        # 跳过非视频文件
        if not filename.lower().endswith((".mp4", ".mov", ".avi", ".mkv", ".mpeg")):
            continue

        file_extension = filename.split(".")[-1]  # 视频格式提取
        new_filename = f"{speaker_lowercase}_{video_index}.{file_extension}"
        new_file_path = os.path.join(speaker_directory, new_filename)

        # 重命名
        os.rename(file_path, new_file_path)

        print(f"{filename}  →  {new_filename}")

        video_index += 1

print("\n所有视频文件重命名完成！")




video_extension_tuple = (".mp4", ".mov", ".avi", ".mkv", ".mpeg")

print("======== 每个名字的样本量统计 ========")

for speaker_name in valid_name_list:
    speaker_directory = os.path.join(root_data_directory, speaker_name)

    if not os.path.isdir(speaker_directory):
        print(f"[警告] 找不到文件夹：{speaker_name}")
        continue

    video_file_list = [
        filename for filename in os.listdir(speaker_directory)
        if filename.lower().endswith(video_extension_tuple)
    ]
    video_file_list.sort()

    sample_count = len(video_file_list)
    print(f"{speaker_name:12s} -> {sample_count:2d} 个视频样本")

print("\n======== 各视频的分辨率 / 帧率 / 音频采样率 ========")

def probe_audio_sample_rate(video_file_path: str):
    """使用 ffprobe 读取音频采样率，返回 int 或 None"""
    try:
        command_list = [
            "ffprobe",
            "-v", "quiet",
            "-print_format", "json",
            "-show_streams",
            video_file_path
        ]
        process_result = subprocess.run(
            command_list,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        if process_result.returncode != 0:
            return None

        probe_data = json.loads(process_result.stdout)
        stream_list = probe_data.get("streams", [])
        for stream_info in stream_list:
            if stream_info.get("codec_type") == "audio":
                sample_rate_string = stream_info.get("sample_rate")
                if sample_rate_string is not None:
                    return int(sample_rate_string)
        return None
    except Exception:
        return None


for speaker_name in valid_name_list:
    speaker_directory = os.path.join(root_data_directory, speaker_name)
    if not os.path.isdir(speaker_directory):
        continue

    video_file_list = [
        filename for filename in os.listdir(speaker_directory)
        if filename.lower().endswith(video_extension_tuple)
    ]
    video_file_list.sort()

    for filename in video_file_list:
        video_path = os.path.join(speaker_directory, filename)

        video_capture = cv.VideoCapture(video_path)
        frame_width = int(video_capture.get(cv.CAP_PROP_FRAME_WIDTH))
        frame_height = int(video_capture.get(cv.CAP_PROP_FRAME_HEIGHT))
        frame_rate = float(video_capture.get(cv.CAP_PROP_FPS))
        video_capture.release()

        audio_sample_rate = probe_audio_sample_rate(video_path)

        print(
            f"{speaker_name:12s} | {filename:15s} | "
            f"{frame_width:4d}x{frame_height:4d} | "
            f"{frame_rate:6.2f} fps | "
            f"audio sr: {audio_sample_rate if audio_sample_rate else '未知'}"
        )

print("\n检查完成。")
