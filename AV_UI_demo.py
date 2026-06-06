#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tkinter UI for the audio/visual late-fusion demo."""

from __future__ import annotations

import argparse
import os
import queue
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import tkinter as tk

import numpy as np

from audio_pipeline.A_005_audio_interface import predict_audio_proba
from AV_009_late_fusion_demo import (
    fuse_modalities,
    get_top_k_indices,
    label_list,
    predict_visual_proba,
    video_extension_tuple,
)


PROJECT_DIR = Path(__file__).resolve().parent
AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg"}
VIDEO_EXTENSIONS = set(video_extension_tuple)
DEFAULT_AUDIO_WEIGHT = 0.7


def is_video(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTENSIONS


def is_audio(path: Path) -> bool:
    return path.suffix.lower() in AUDIO_EXTENSIONS


def infer_dataset_audio_path(video_path: Path) -> Path | None:
    try:
        relative = video_path.resolve().relative_to((PROJECT_DIR / "data" / "raw_data").resolve())
    except ValueError:
        return None

    if len(relative.parts) < 2:
        return None

    speaker_name = relative.parts[0]
    return PROJECT_DIR / "data" / "processed_audio" / speaker_name / f"{video_path.stem}.wav"


def extract_audio_with_ffmpeg(video_path: Path) -> Path | None:
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        return None

    output_dir = PROJECT_DIR / "data" / "tmp_ui"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{video_path.stem}_ui.wav"
    command = [
        ffmpeg_path,
        "-y",
        "-i",
        str(video_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-vn",
        str(output_path),
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0 or not output_path.exists() or output_path.stat().st_size == 0:
        return None
    return output_path


def resolve_audio_path(media_path: Path, explicit_audio_path: Path | None) -> tuple[Path | None, str]:
    if explicit_audio_path and explicit_audio_path.exists():
        return explicit_audio_path, "使用手动选择的音频文件。"

    if is_audio(media_path):
        return media_path, "使用当前选择的音频文件。"

    inferred_path = infer_dataset_audio_path(media_path)
    if inferred_path and inferred_path.exists():
        return inferred_path, f"自动匹配数据集音频: {inferred_path.name}"

    extracted_path = extract_audio_with_ffmpeg(media_path)
    if extracted_path:
        return extracted_path, f"已用 ffmpeg 提取音频: {extracted_path.name}"

    return None, "没有可用音频。外部视频请手动选择 WAV，或安装 ffmpeg。"


def format_top_k(probability_vector: np.ndarray | None, top_k: int = 3) -> list[tuple[str, float]]:
    if probability_vector is None:
        return []
    return [
        (label_list[int(index)], float(probability_vector[int(index)]))
        for index in get_top_k_indices(probability_vector, top_k=top_k)
    ]


def confidence_stats(probability_vector: np.ndarray | None) -> tuple[float, float]:
    if probability_vector is None or len(probability_vector) == 0:
        return 0.0, 0.0

    sorted_probabilities = np.sort(probability_vector)[::-1]
    top1 = float(sorted_probabilities[0])
    top2 = float(sorted_probabilities[1]) if len(sorted_probabilities) > 1 else 0.0
    return top1, top1 - top2


def choose_audio_weight(
    audio_probability: np.ndarray | None,
    visual_probability: np.ndarray | None,
) -> tuple[float, str]:
    if audio_probability is None and visual_probability is None:
        return DEFAULT_AUDIO_WEIGHT, "两个模型都没有输出，使用默认权重。"
    if audio_probability is None:
        return 0.0, "音频不可用，使用纯视觉预测。"
    if visual_probability is None:
        return 1.0, "视觉不可用，使用纯音频预测。"

    audio_confidence, audio_margin = confidence_stats(audio_probability)
    visual_confidence, visual_margin = confidence_stats(visual_probability)

    if audio_confidence >= 0.85 or audio_margin >= 0.50:
        return 0.75, "音频置信度高，融合时提高音频权重。"
    if audio_confidence < 0.45 or audio_margin < 0.12:
        return 0.30, "音频置信度弱，融合时提高视觉权重。"
    if visual_confidence - audio_confidence > 0.30 and visual_margin > 0.30:
        return 0.45, "视觉置信度更强，适当降低音频权重。"
    return 0.60, "两个模态都可用，采用略偏音频的平衡权重。"


class FusionDemoApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("音视频人名识别")
        self.root.geometry("980x680")
        self.root.minsize(900, 600)

        self.message_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.worker: threading.Thread | None = None

        self.media_path_var = tk.StringVar()
        self.audio_path_var = tk.StringVar()
        self.audio_weight_var = tk.DoubleVar(value=DEFAULT_AUDIO_WEIGHT)
        self.auto_weight_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="请选择一个视频或音频文件。")
        self.weight_label_var = tk.StringVar()

        self._build_ui()
        self._update_weight_label()
        self.root.after(100, self._poll_queue)

    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(3, weight=1)

        header = ttk.Frame(self.root, padding=(16, 14, 16, 8))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)

        title = ttk.Label(header, text="音视频人名识别 Demo", font=("Segoe UI", 16, "bold"))
        title.grid(row=0, column=0, sticky="w")
        self.status_label = ttk.Label(header, textvariable=self.status_var)
        self.status_label.grid(row=1, column=0, sticky="w", pady=(4, 0))

        file_panel = ttk.Frame(self.root, padding=(16, 8, 16, 8))
        file_panel.grid(row=1, column=0, sticky="ew")
        file_panel.columnconfigure(1, weight=1)

        ttk.Label(file_panel, text="媒体文件").grid(row=0, column=0, sticky="w", padx=(0, 8))
        ttk.Entry(file_panel, textvariable=self.media_path_var).grid(row=0, column=1, sticky="ew")
        ttk.Button(file_panel, text="选择", command=self._browse_media).grid(row=0, column=2, padx=(8, 0))

        ttk.Label(file_panel, text="音频覆盖").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=(8, 0))
        ttk.Entry(file_panel, textvariable=self.audio_path_var).grid(row=1, column=1, sticky="ew", pady=(8, 0))
        ttk.Button(file_panel, text="选择", command=self._browse_audio).grid(row=1, column=2, padx=(8, 0), pady=(8, 0))

        control_panel = ttk.Frame(self.root, padding=(16, 8, 16, 12))
        control_panel.grid(row=2, column=0, sticky="ew")
        control_panel.columnconfigure(1, weight=1)

        ttk.Label(control_panel, textvariable=self.weight_label_var).grid(row=0, column=0, sticky="w", padx=(0, 12))
        weight_slider = ttk.Scale(
            control_panel,
            from_=0.0,
            to=1.0,
            variable=self.audio_weight_var,
            command=lambda _value: self._update_weight_label(),
        )
        weight_slider.grid(row=0, column=1, sticky="ew")
        ttk.Checkbutton(
            control_panel,
            text="自动权重",
            variable=self.auto_weight_var,
            command=self._update_weight_label,
        ).grid(row=0, column=2, padx=(12, 0))
        ttk.Button(control_panel, text="运行", command=self._start_prediction).grid(row=0, column=3, padx=(12, 0))
        ttk.Button(control_panel, text="清空", command=self._clear_results).grid(row=0, column=4, padx=(8, 0))

        result_panel = ttk.Frame(self.root, padding=(16, 6, 16, 16))
        result_panel.grid(row=3, column=0, sticky="nsew")
        result_panel.columnconfigure((0, 1, 2), weight=1)
        result_panel.rowconfigure(1, weight=1)

        self.audio_tree = self._make_result_table(result_panel, "音频模型", 0)
        self.visual_tree = self._make_result_table(result_panel, "视觉模型", 1)
        self.fusion_tree = self._make_result_table(result_panel, "融合结果", 2)

        detail_frame = ttk.LabelFrame(self.root, text="运行信息", padding=(12, 8, 12, 12))
        detail_frame.grid(row=4, column=0, sticky="ew", padx=16, pady=(0, 16))
        detail_frame.columnconfigure(0, weight=1)
        self.detail_text = tk.Text(detail_frame, height=6, wrap="word")
        self.detail_text.grid(row=0, column=0, sticky="ew")
        self.detail_text.configure(state="disabled")

    def _make_result_table(self, parent: ttk.Frame, title: str, column: int) -> ttk.Treeview:
        frame = ttk.LabelFrame(parent, text=title, padding=(10, 8, 10, 10))
        frame.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else 8, 0))
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)

        tree = ttk.Treeview(frame, columns=("rank", "label", "prob"), show="headings", height=8)
        tree.heading("rank", text="#")
        tree.heading("label", text="姓名")
        tree.heading("prob", text="置信度")
        tree.column("rank", width=42, anchor="center", stretch=False)
        tree.column("label", width=130, anchor="center")
        tree.column("prob", width=110, anchor="center")
        tree.grid(row=0, column=0, sticky="nsew")
        return tree

    def _browse_media(self) -> None:
        path = filedialog.askopenfilename(
            title="选择视频或音频文件",
            initialdir=str(PROJECT_DIR / "data"),
            filetypes=[
                ("媒体文件", "*.mp4 *.mov *.avi *.mkv *.wav *.flac *.mp3 *.m4a *.aac *.ogg"),
                ("视频文件", "*.mp4 *.mov *.avi *.mkv"),
                ("音频文件", "*.wav *.flac *.mp3 *.m4a *.aac *.ogg"),
                ("全部文件", "*.*"),
            ],
        )
        if path:
            self.media_path_var.set(path)

    def _browse_audio(self) -> None:
        path = filedialog.askopenfilename(
            title="选择音频覆盖文件",
            initialdir=str(PROJECT_DIR / "data" / "processed_audio"),
            filetypes=[
                ("音频文件", "*.wav *.flac *.mp3 *.m4a *.aac *.ogg"),
                ("全部文件", "*.*"),
            ],
        )
        if path:
            self.audio_path_var.set(path)

    def _update_weight_label(self) -> None:
        audio_weight = self.audio_weight_var.get()
        mode = "自动" if self.auto_weight_var.get() else "手动"
        self.weight_label_var.set(f"融合权重({mode})  音频: {audio_weight:.2f}  视觉: {1.0 - audio_weight:.2f}")

    def _set_status(self, text: str) -> None:
        self.status_var.set(text)

    def _append_detail(self, text: str) -> None:
        self.detail_text.configure(state="normal")
        self.detail_text.insert("end", text + "\n")
        self.detail_text.see("end")
        self.detail_text.configure(state="disabled")

    def _clear_results(self) -> None:
        for tree in (self.audio_tree, self.visual_tree, self.fusion_tree):
            tree.delete(*tree.get_children())
        self.detail_text.configure(state="normal")
        self.detail_text.delete("1.0", "end")
        self.detail_text.configure(state="disabled")
        self._set_status("请选择一个视频或音频文件。")

    def _start_prediction(self) -> None:
        if self.worker and self.worker.is_alive():
            messagebox.showinfo("正在运行", "当前已有预测任务在运行。")
            return

        media_text = self.media_path_var.get().strip()
        if not media_text:
            messagebox.showwarning("缺少文件", "请先选择一个媒体文件。")
            return

        media_path = Path(media_text)
        if not media_path.exists():
            messagebox.showerror("找不到文件", str(media_path))
            return

        explicit_audio_text = self.audio_path_var.get().strip()
        explicit_audio_path = Path(explicit_audio_text) if explicit_audio_text else None
        if explicit_audio_path and not explicit_audio_path.exists():
            messagebox.showerror("找不到文件", str(explicit_audio_path))
            return

        self._clear_results()
        self._set_status("正在预测...")
        self.worker = threading.Thread(
            target=self._run_prediction_worker,
            args=(
                media_path,
                explicit_audio_path,
                float(self.audio_weight_var.get()),
                bool(self.auto_weight_var.get()),
            ),
            daemon=True,
        )
        self.worker.start()

    def _run_prediction_worker(
        self,
        media_path: Path,
        explicit_audio_path: Path | None,
        requested_audio_weight: float,
        use_auto_weight: bool,
    ) -> None:
        try:
            messages: list[str] = [f"媒体文件: {media_path}"]
            audio_probability = None
            visual_probability = None

            audio_path, audio_message = resolve_audio_path(media_path, explicit_audio_path)
            messages.append(audio_message)
            if audio_path:
                messages.append(f"音频文件: {audio_path}")
                audio_probability = predict_audio_proba(str(audio_path))

            if is_video(media_path):
                messages.append("正在从视频帧提取嘴部 ROI 并运行视觉模型。")
                visual_probability = predict_visual_proba(str(media_path))
                if visual_probability is None:
                    messages.append("视觉模型没有找到可用的嘴部 ROI 帧。")
            elif is_audio(media_path):
                messages.append("当前选择的是音频文件，跳过视觉模型。")
            else:
                messages.append("文件类型不支持视觉模型。")

            if use_auto_weight:
                audio_weight, weight_reason = choose_audio_weight(audio_probability, visual_probability)
                messages.append(f"自动权重策略: {weight_reason}")
            else:
                audio_weight = requested_audio_weight
                messages.append("使用手动滑条权重。")
            visual_weight = 1.0 - audio_weight
            fusion_probability = fuse_modalities(
                audio_probability,
                visual_probability,
                audio_weight_value=audio_weight,
                visual_weight_value=visual_weight,
            )
            messages.append(f"最终融合权重: 音频={audio_weight:.2f}, 视觉={visual_weight:.2f}")

            result = {
                "audio": format_top_k(audio_probability),
                "visual": format_top_k(visual_probability),
                "fusion": format_top_k(fusion_probability),
                "messages": messages,
                "audio_weight": audio_weight,
            }
            self.message_queue.put(("result", result))
        except Exception as exc:
            self.message_queue.put(("error", f"{type(exc).__name__}: {exc}"))

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self.message_queue.get_nowait()
                if kind == "result":
                    self._show_result(payload)  # type: ignore[arg-type]
                elif kind == "error":
                    self._set_status("预测失败。")
                    messagebox.showerror("预测失败", str(payload))
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _show_result(self, result: dict[str, object]) -> None:
        self._fill_tree(self.audio_tree, result["audio"])  # type: ignore[arg-type]
        self._fill_tree(self.visual_tree, result["visual"])  # type: ignore[arg-type]
        self._fill_tree(self.fusion_tree, result["fusion"])  # type: ignore[arg-type]

        for message in result["messages"]:  # type: ignore[index]
            self._append_detail(str(message))

        fusion_rows = result["fusion"]  # type: ignore[index]
        audio_weight = result.get("audio_weight")
        if isinstance(audio_weight, float):
            self.audio_weight_var.set(audio_weight)
            self._update_weight_label()

        if fusion_rows:
            top_label, top_probability = fusion_rows[0]
            self._set_status(f"完成。融合 Top-1: {top_label} ({top_probability:.3f})")
        else:
            self._set_status("完成，但没有可用预测结果。")

    def _fill_tree(self, tree: ttk.Treeview, rows: list[tuple[str, float]]) -> None:
        tree.delete(*tree.get_children())
        if not rows:
            tree.insert("", "end", values=("-", "跳过", "-"))
            return

        for rank, (label, probability) in enumerate(rows, start=1):
            tree.insert("", "end", values=(rank, label, f"{probability:.3f}"))


def self_test() -> int:
    required_paths = [
        PROJECT_DIR / "models" / "speech_cnn_model_advanced.keras",
        PROJECT_DIR / "models" / "visual_v2_best.pkl",
        PROJECT_DIR / "models" / "visual_scaler_v2.pkl",
        PROJECT_DIR / "utils" / "deploy.prototxt",
        PROJECT_DIR / "utils" / "res10_300x300_ssd_iter_140000.caffemodel",
    ]
    missing = [path for path in required_paths if not path.exists()]
    if missing:
        print("Missing required files:")
        for path in missing:
            print(" -", path)
        return 1

    print("AV_UI_demo self-test OK")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Audio-visual speech recognition UI")
    parser.add_argument("--self-test", action="store_true", help="check imports and required files without opening UI")
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    root = tk.Tk()
    FusionDemoApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
