import os
import cv2 as cv
import numpy as np

# 提取帧

current_script_directory = os.path.dirname(os.path.abspath(__file__))

# 输入目录：原始视频
raw_video_root_directory = os.path.join(current_script_directory, "data", "raw_data")

# 输出目录：抽帧后保存
processed_frame_root_directory = os.path.join(current_script_directory, "data", "processed_frames")
os.makedirs(processed_frame_root_directory, exist_ok=True)

valid_name_list = [
    "Ahmed", "Amber", "Charlie", "Christopher", "Dominic",
    "Emad", "Emma", "Hannah", "Imogen", "Jess",
    "Josh", "Joshua", "Kailong", "Kira", "Manwel",
    "Mateusz", "Ngozi", "Riley", "Sivaprasath", "Zack"
]

video_extension_tuple = (".mp4", ".mov", ".avi", ".mkv", ".mpeg")

num_frames_to_extract = 60

print(f"======== 开始抽取每个视频的 {num_frames_to_extract} 帧 ========\n")

failed_video_list = []

for speaker_name in valid_name_list:
    speaker_directory = os.path.join(raw_video_root_directory, speaker_name)

    if not os.path.isdir(speaker_directory):
        print(f"[WARN] 跳过缺失文件夹：{speaker_name}")
        failed_video_list.append(f"[MissingFolder] {speaker_name}")
        continue

    # 创建 speaker 输出目录
    speaker_frame_output_directory = os.path.join(processed_frame_root_directory, speaker_name)
    os.makedirs(speaker_frame_output_directory, exist_ok=True)

    # 找到所有视频
    video_file_list = [
        filename for filename in os.listdir(speaker_directory)
        if filename.lower().endswith(video_extension_tuple)
    ]
    video_file_list.sort()

    for filename in video_file_list:
        video_path = os.path.join(speaker_directory, filename)
        file_stem = os.path.splitext(filename)[0]

        # 为该视频创建独立目录
        single_video_output_directory = os.path.join(speaker_frame_output_directory, file_stem)
        os.makedirs(single_video_output_directory, exist_ok=True)

        # 打开视频
        video_capture = cv.VideoCapture(video_path)
        frame_total_count = int(video_capture.get(cv.CAP_PROP_FRAME_COUNT))

        if frame_total_count <= 0:
            print(f"[ERROR] 无法读取视频帧数：{speaker_name}/{filename}")
            failed_video_list.append(f"[UnreadableVideo] {speaker_name}/{filename}")
            continue

        print(f"{speaker_name:12s} | {filename:15s} | 帧数: {frame_total_count}")

        # 均匀抽取 60 帧
        if frame_total_count < num_frames_to_extract:
            # 如果视频帧数比 60 少，我们重复取直到够数
            target_frame_indices = np.linspace(
                0, frame_total_count - 1, frame_total_count
            ).astype(int).tolist()

            repeat_count = num_frames_to_extract - frame_total_count
            target_frame_indices += [frame_total_count - 1] * repeat_count
        else:
            target_frame_indices = np.linspace(
                0, frame_total_count - 1, num_frames_to_extract
            ).astype(int).tolist()

        # 抽帧保存
        for frame_index, target_index in enumerate(target_frame_indices, start=1):
            video_capture.set(cv.CAP_PROP_POS_FRAMES, target_index)
            ret, frame_image = video_capture.read()

            if not ret:
                print(f"[ERROR] 第 {frame_index} 帧抽取失败：{speaker_name}/{filename}")
                failed_video_list.append(f"[FrameReadError] {speaker_name}/{filename}")
                continue

            output_frame_path = os.path.join(
                single_video_output_directory,
                f"frame_{frame_index}.jpg"
            )
            cv.imwrite(output_frame_path, frame_image)

        video_capture.release()

print("\n======== 抽帧完成 ========")
print(f"输出帧目录：{processed_frame_root_directory}\n")

if len(failed_video_list) > 0:
    print("[WARN] 以下视频抽帧失败，请检查：")
    for failed_item in failed_video_list:
        print("   -", failed_item)
else:
    print(f"[OK] 全部视频成功抽取 {num_frames_to_extract} 帧！")
