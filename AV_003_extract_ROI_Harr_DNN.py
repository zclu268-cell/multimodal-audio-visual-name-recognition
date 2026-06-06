import os
import cv2 as cv
import numpy as np
from tqdm import tqdm
import time
import csv
import json
# import mediapipe as mp
#
# mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
#     static_image_mode=False,
#     max_num_faces=1,
#     refine_landmarks=True,   # 启动高精度嘴唇 & 眼睛 landmarks
#     min_detection_confidence=0.5,
#     min_tracking_confidence=0.5
# )

# ======================================================
# 1. HaarCascade + DNN fallback
# ======================================================

face_cascade_path = "utils/haarcascade_frontalface_default.xml"
face_detector_haar = cv.CascadeClassifier(face_cascade_path)

# ⚠️ 你下载后填写路径
DNN_PROTO = "utils/deploy.prototxt"        # <--- fill this
DNN_MODEL = "utils/res10_300x300_ssd_iter_140000.caffemodel"  # <--- fill this

face_net_dnn = cv.dnn.readNetFromCaffe(DNN_PROTO, DNN_MODEL)


# ======================================================
# 2. 路径
# ======================================================
current_script_directory = os.path.dirname(os.path.abspath(__file__))
raw_video_root_directory = os.path.join(current_script_directory, "data", "raw_data")
processed_roi_root_directory = os.path.join(current_script_directory, "data", "processed_roi_fallback")
os.makedirs(processed_roi_root_directory, exist_ok=True)

valid_name_list = [
    "Ahmed", "Amber", "Charlie", "Christopher", "Dominic",
    "Emad", "Emma", "Hannah", "Imogen", "Jess",
    "Josh", "Joshua", "Kailong", "Kira", "Manwel",
    "Mateusz", "Ngozi", "Riley", "Sivaprasath", "Zack"
]

video_exts = (".mp4", ".mov", ".avi", ".mkv", ".mpeg")
num_frames_to_extract = 60
target_resize_size = 64


# ======================================================
# Resize ROI
# ======================================================
def resize_mouth_roi(img, target_size=64):
    h, w = img.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv.resize(img, (new_w, new_h))
    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    x0, y0 = (target_size - new_w) // 2, (target_size - new_h) // 2
    canvas[y0:y0+new_h, x0:x0+new_w] = resized
    return canvas


# ======================================================
# Haar detector
# ======================================================
def detect_face_haar(frame):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    faces = face_detector_haar.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=5, minSize=(100, 100)
    )
    if len(faces) == 0:
        return None
    faces = sorted(faces, key=lambda b: b[2]*b[3], reverse=True)
    return faces[0]


# ======================================================
# DNN detector
# ======================================================
def detect_face_dnn(frame):
    (h, w) = frame.shape[:2]
    blob = cv.dnn.blobFromImage(frame, 1.0, (300,300), (104,177,123))
    face_net_dnn.setInput(blob)
    detections = face_net_dnn.forward()

    best_box = None
    best_area = 0

    for i in range(detections.shape[2]):
        conf = detections[0,0,i,2]
        if conf < 0.5:
            continue
        box = detections[0,0,i,3:7] * np.array([w,h,w,h])
        x1,y1,x2,y2 = box.astype(int)
        area = (x2-x1)*(y2-y1)
        if area > best_area:
            best_area = area
            best_box = (x1, y1, x2-x1, y2-y1)

    return best_box


# ======================================================
# MediaPipe Face Mesh - Mouth ROI Extractor
# ======================================================
# standard 11-point lip landmark indices
LIP_IDX = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291]


# def extract_roi_mediapipe(frame):
#     """Return mouth ROI cropped from MediaPipe FaceMesh landmarks."""
#     h, w = frame.shape[:2]
#
#     rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
#     result = mp_face_mesh.process(rgb)
#
#     if not result.multi_face_landmarks:
#         return None  # face not detected
#
#     lm = result.multi_face_landmarks[0]
#
#     # Collect all lip points
#     pts = []
#     for idx in LIP_IDX:
#         x = int(lm.landmark[idx].x * w)
#         y = int(lm.landmark[idx].y * h)
#         pts.append([x, y])
#
#     pts = np.array(pts)
#
#     # bounding box for lips
#     min_x, min_y = pts[:, 0].min(), pts[:, 1].min()
#     max_x, max_y = pts[:, 0].max(), pts[:, 1].max()
#
#     # Add a margin for more context
#     pad = 5
#     x1 = max(min_x - pad, 0)
#     y1 = max(min_y - pad, 0)
#     x2 = min(max_x + pad, w)
#     y2 = min(max_y + pad, h)
#
#     roi = frame[y1:y2, x1:x2]
#
#     if roi.size == 0:
#         return None
#
#     roi = resize_mouth_roi(roi, target_size=target_resize_size)
#     return roi


# ======================================================
# ROI calc
# ======================================================
def compute_mouth_roi(frame, face_box):
    x, y, w, h = face_box
    y1 = y + int(h*0.69)
    y2 = y + int(h*0.95)
    x1 = x + int(w*0.30)
    x2 = x + int(w*0.70)
    return frame[y1:y2, x1:x2]


# ======================================================
# 日志
# ======================================================
log_csv_path = os.path.join(processed_roi_root_directory, "roi_log_fallback.csv")
csv_file = None
writer = None


def main(model="DNN"):
    global csv_file, writer

    print(f"extract ROI model: {model}")
    csv_file = open(log_csv_path, "w", newline="", encoding="utf-8")
    writer = csv.writer(csv_file)
    writer.writerow(["speaker", "video", "haar_used", "dnn_used", "successes", "fails", "success_rate"])

    # 主流程
    total_videos = sum(
        len([f for f in os.listdir(os.path.join(raw_video_root_directory, sp)) if f.endswith(video_exts)])
        for sp in valid_name_list
    )

    pbar = tqdm(total=total_videos)

    for speaker in valid_name_list:
        sp_dir = os.path.join(raw_video_root_directory, speaker)
        if not os.path.isdir(sp_dir):
            continue

        out_sp_dir = os.path.join(processed_roi_root_directory, speaker)
        os.makedirs(out_sp_dir, exist_ok=True)

        videos = sorted([f for f in os.listdir(sp_dir) if f.lower().endswith(video_exts)])

        for video in videos:
            pbar.set_description(f"Fallback {speaker}/{video}")

            cap = cv.VideoCapture(os.path.join(sp_dir, video))
            tframes = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
            indices = np.linspace(0, tframes-1, num_frames_to_extract).astype(int)

            stem = os.path.splitext(video)[0]
            out_vid_dir = os.path.join(out_sp_dir, stem)
            os.makedirs(out_vid_dir, exist_ok=True)

            success = fail = 0
            haar_used = dnn_used = 0

            metadata = {
                "speaker": speaker,
                "video": video,
                "frames": num_frames_to_extract,
                "face_detector_used": None,
                "success_rate": None
            }

            for idx in indices:
                cap.set(cv.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if not ret:
                    fail += 1
                    continue

                if model == "Haar":
                    # 1) Haar
                    box = detect_face_haar(frame)
                    if box is not None:
                        dnn_used += 1
                    else:
                        fail += 1
                        continue
                elif model == "DNN":
                    # 2) fallback to DNN
                    box = detect_face_dnn(frame)
                    if box is not None:
                        dnn_used += 1
                    else:
                        fail += 1
                        continue

                # elif model == "MediaPipe":
                #     # 3) MediaPipe Face Mesh
                #     roi = extract_roi_mediapipe(frame)
                #     if roi is None:
                #         fail += 1
                #         continue

                else:
                    raise ValueError("Unknown ROI model type.")

                roi = compute_mouth_roi(frame, box)
                roi = resize_mouth_roi(roi, target_size=target_resize_size)

                success += 1
                cv.imwrite(os.path.join(out_vid_dir, f"{stem}_roi_{success}.png"), roi)

            cap.release()

            rate = success / num_frames_to_extract
            metadata["success_rate"] = rate
            metadata["face_detector_used"] = "fallback"

            # write metadata.json
            json.dump(metadata, open(os.path.join(out_vid_dir, "metadata.json"), "w", encoding="utf-8"), indent=4)

            writer.writerow([speaker, video, haar_used, dnn_used, success, fail, rate])
            pbar.update(1)

    csv_file.close()
    csv_file = None
    writer = None
    pbar.close()

    print("\nROI extraction (Haar→DNN fallback) complete!")




if __name__ == '__main__':
    main("DNN")
    # main("MediaPipe")



