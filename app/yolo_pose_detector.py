from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass(frozen=True)
class PoseResult:
    """单帧姿态检测结果。"""

    keypoints: np.ndarray
    confidence: np.ndarray
    annotated_frame: np.ndarray


class YOLOPoseDetector:
    """YOLO 姿态检测封装，默认使用适合 CPU 的 yolov8n-pose 轻量模型。"""

    def __init__(
        self,
        model_path: str = "models/yolov8n-pose.pt",
        image_size: int = 416,
        confidence_threshold: float = 0.35,
    ) -> None:
        self.model_path = self._resolve_model_path(model_path)
        # CPU 上输入尺寸不宜过大；416 在速度和关键点精度之间比较折中。
        self.image_size = image_size
        self.confidence_threshold = confidence_threshold
        self.model = YOLO(str(self.model_path))

    def detect(self, frame: np.ndarray) -> Optional[PoseResult]:
        # 显式指定 device="cpu"，避免在无 GPU 电脑上做错误的设备探测。
        results = self.model.predict(
            source=frame,
            imgsz=self.image_size,
            conf=self.confidence_threshold,
            device="cpu",
            verbose=False,
        )

        if not results:
            return None

        result = results[0]
        annotated = result.plot()

        if result.keypoints is None or result.keypoints.xy is None:
            return PoseResult(np.empty((0, 2)), np.empty((0,)), annotated)

        keypoints_xy = result.keypoints.xy.cpu().numpy()
        keypoints_conf = result.keypoints.conf.cpu().numpy()
        if len(keypoints_xy) == 0:
            return PoseResult(np.empty((0, 2)), np.empty((0,)), annotated)

        # 摄像头里可能出现多个人，只取画面中关键点包围面积最大的人作为计数对象。
        person_index = self._largest_person_index(keypoints_xy)
        return PoseResult(
            keypoints=keypoints_xy[person_index],
            confidence=keypoints_conf[person_index],
            annotated_frame=annotated,
        )

    @staticmethod
    def _resolve_model_path(model_path: str) -> Path | str:
        path = Path(model_path)
        if path.exists():
            return path
        path.parent.mkdir(parents=True, exist_ok=True)
        # ultralytics 识别官方模型名后会自动下载；首次运行会生成 yolov8n-pose.pt。
        if path.name == "yolov8n-pose.pt":
            return path.name
        return model_path

    @staticmethod
    def _largest_person_index(keypoints_xy: np.ndarray) -> int:
        best_index = 0
        best_area = -1.0
        for index, person in enumerate(keypoints_xy):
            # 过滤掉坐标为 0 的无效点，再估计人体在画面中的占用面积。
            visible = person[(person[:, 0] > 0) & (person[:, 1] > 0)]
            if len(visible) < 2:
                continue
            x, y, w, h = cv2.boundingRect(visible.astype(np.float32))
            area = float(w * h)
            if area > best_area:
                best_area = area
                best_index = index
        return best_index
