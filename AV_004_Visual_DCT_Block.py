import os
import cv2 as cv
import numpy as np
from tqdm import tqdm

current_script_directory = os.path.dirname(os.path.abspath(__file__))

roi_root_directory = os.path.join(current_script_directory, "data", "processed_roi_fallback")

output_feature_directory = os.path.join(current_script_directory, "data", "visual_features")
os.makedirs(output_feature_directory, exist_ok=True)

valid_name_list = [
    "Ahmed", "Amber", "Charlie", "Christopher", "Dominic",
    "Emad", "Emma", "Hannah", "Imogen", "Jess",
    "Josh", "Joshua", "Kailong", "Kira", "Manwel",
    "Mateusz", "Ngozi", "Riley", "Sivaprasath", "Zack"
]

label_map = {name: idx for idx, name in enumerate(valid_name_list)}

# --------------------------------------------------------
# 1) Block DCT（8×8）函数：保持 4096 维 flatten 结构
# --------------------------------------------------------
def compute_block_dct(image_64x64):

    image_gray = cv.cvtColor(image_64x64, cv.COLOR_BGR2GRAY)
    image_float = np.float32(image_gray) / 255.0

    block_size = 8
    all_blocks = []

    # 按 (8×8) block 遍历
    for vertical_block in range(0, 64, block_size):
        for horizontal_block in range(0, 64, block_size):

            block = image_float[
                vertical_block : vertical_block + block_size,
                horizontal_block : horizontal_block + block_size
            ]

            block_dct = cv.dct(block)
            block_flat = block_dct.flatten()

            all_blocks.append(block_flat)

    # 一个 block = 64 维，共 64 个 block → 4096维
    return np.concatenate(all_blocks)


# --------------------------------------------------------
# 读取数据、逐视频生成特征
# --------------------------------------------------------

X_feature_list = []
y_label_list = []
video_path_list = []

total_videos = 0
for speaker_name in valid_name_list:
    speaker_dir = os.path.join(roi_root_directory, speaker_name)
    if os.path.isdir(speaker_dir):
        total_videos += len(os.listdir(speaker_dir))

progress_bar = tqdm(total=total_videos, desc="提取视觉 Block DCT 特征")

for speaker_name in valid_name_list:
    speaker_directory = os.path.join(roi_root_directory, speaker_name)
    if not os.path.isdir(speaker_directory):
        continue

    for video_folder in os.listdir(speaker_directory):
        video_path = os.path.join(speaker_directory, video_folder)
        if not os.path.isdir(video_path):
            continue

        progress_bar.set_description(f"{speaker_name}/{video_folder}")

        frame_list = [
            f for f in os.listdir(video_path)
            if f.lower().endswith(".png")
        ]
        frame_list.sort()

        dct_frames = []

        for frame_file in frame_list:
            frame_path = os.path.join(video_path, frame_file)
            frame_img = cv.imread(frame_path)

            if frame_img is None:
                continue

            block_dct_vector = compute_block_dct(frame_img)
            dct_frames.append(block_dct_vector)

        if len(dct_frames) == 0:
            continue

        # ---- 视频级特征：求平均（仍然是 4096 维） ----
        video_feature_vector = np.mean(dct_frames, axis=0)

        X_feature_list.append(video_feature_vector)
        y_label_list.append(label_map[speaker_name])

        video_path_list.append(video_path)

        progress_bar.update(1)

progress_bar.close()

X_feature_matrix = np.vstack(X_feature_list)
y_label_array = np.array(y_label_list)

np.save(os.path.join(output_feature_directory, "X_visual_fullDCT.npy"), X_feature_matrix)
np.save(os.path.join(output_feature_directory, "y_visual_labels.npy"), y_label_array)

# 保存 video_path 列表
np.save(os.path.join(output_feature_directory, "visual_video_paths.npy"), np.array(video_path_list))
print("视频路径数量:", len(video_path_list))

print("\n提取完成！")
print("视觉特征 shape:", X_feature_matrix.shape)
print("标签 shape:", y_label_array.shape)
print("数据已保存至:", output_feature_directory)
