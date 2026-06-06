import os
import subprocess

# ========== 函数：检查 ffmpeg 是否可用 ==========
def check_ffmpeg_available():
    try:
        ffmpeg_test = subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        if ffmpeg_test.returncode == 0:
            print("ffmpeg 已检测到，可以正常使用。\n")
            return True
        else:
            print("[WARN] ffmpeg 未能正确运行，请检查系统 PATH。\n")
            return False
    except FileNotFoundError:
        print("[ERROR] 未检测到 ffmpeg，请先安装并加入系统 PATH。\n")
        return False


# ========== 主脚本开始 ==========
if not check_ffmpeg_available():
    raise SystemExit("无法继续，请安装 ffmpeg。")


# 自动定位脚本所在路径
current_script_directory = os.path.dirname(os.path.abspath(__file__))

# 输入视频路径
root_data_directory = os.path.join(current_script_directory, "data", "raw_data")

# 输出音频路径（按 speaker 分文件夹）
output_audio_root_directory = os.path.join(current_script_directory, "data", "processed_audio")
os.makedirs(output_audio_root_directory, exist_ok=True)

# 20 个合法的名字
valid_name_list = [
    "Ahmed", "Amber", "Charlie", "Christopher", "Dominic",
    "Emad", "Emma", "Hannah", "Imogen", "Jess",
    "Josh", "Joshua", "Kailong", "Kira", "Manwel",
    "Mateusz", "Ngozi", "Riley", "Sivaprasath", "Zack"
]

video_extension_tuple = (".mp4", ".mov", ".avi", ".mkv", ".mpeg")

print("======== 开始抽取音频（按名字分文件夹，16 kHz mono） ========\n")

failed_video_list = []

for speaker_name in valid_name_list:
    speaker_directory = os.path.join(root_data_directory, speaker_name)

    if not os.path.isdir(speaker_directory):
        print(f"[WARN] 找不到文件夹（已跳过）：{speaker_name}")
        failed_video_list.append(f"[MissingFolder] {speaker_name}")
        continue

    # 为该 speaker 创建一个子文件夹
    speaker_audio_output_directory = os.path.join(output_audio_root_directory, speaker_name)
    os.makedirs(speaker_audio_output_directory, exist_ok=True)

    # 获取视频文件
    video_file_list = [
        filename for filename in os.listdir(speaker_directory)
        if filename.lower().endswith(video_extension_tuple)
    ]
    video_file_list.sort()

    if len(video_file_list) == 0:
        print(f"[WARN] {speaker_name} 文件夹内没有视频文件！")
        failed_video_list.append(f"[NoVideos] {speaker_name}")

    # 遍历每条视频
    for filename in video_file_list:
        video_path = os.path.join(speaker_directory, filename)
        file_stem = os.path.splitext(filename)[0]   # 例如 ahmed_1

        # 输出到该 speaker 的子文件夹
        output_audio_path = os.path.join(speaker_audio_output_directory, f"{file_stem}.wav")

        ffmpeg_command_list = [
            "ffmpeg",
            "-y",
            "-i", video_path,
            "-ac", "1",
            "-ar", "16000",
            "-vn",
            output_audio_path
        ]

        process_result = subprocess.run(ffmpeg_command_list,
                                        stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE,
                                        text=True)

        # 检查是否成功生成音频
        if os.path.exists(output_audio_path) and os.path.getsize(output_audio_path) > 0:
            print(f"{speaker_name:12s} | {filename:15s} → {file_stem}.wav")
        else:
            print(f"[ERROR] 抽取失败：{speaker_name}/{filename}")
            failed_video_list.append(f"{speaker_name}/{filename}")

print("\n======== 音频抽取完成！ ========")
print(f"输出根目录：{output_audio_root_directory}\n")

# ======== 输出失败列表 ========
if len(failed_video_list) > 0:
    print("[WARN] 以下文件抽取失败，请检查：")
    for failed_item in failed_video_list:
        print("   -", failed_item)
else:
    print("[OK] 全部视频转换成功，无任何失败！")
