from __future__ import annotations

import time
from typing import Optional

import cv2
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage

from app.jumping_jack_counter import JumpingJackCounter
from app.utils import cv_frame_to_qimage, draw_status_panel
from app.yolo_pose_detector import YOLOPoseDetector


class CameraThread(QThread):
    # 子线程通过信号把图像、计数和错误传回主线程，避免直接操作 PyQt 控件。
    frame_ready = pyqtSignal(QImage)
    count_changed = pyqtSignal(int, str, str)
    error_occurred = pyqtSignal(str)

    def __init__(
        self,
        camera_index: int = 0,
        parent: Optional[object] = None,
        frame_width: int = 640,
        frame_height: int = 480,
        target_fps: int = 10,
    ) -> None:
        super().__init__(parent)
        self.camera_index = camera_index
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.target_fps = target_fps
        self._running = False
        # YOLO 模型延迟到线程启动后加载，避免主窗口打开时卡住。
        self.detector: Optional[YOLOPoseDetector] = None
        self.counter = JumpingJackCounter()

    def reset_counter(self) -> None:
        self.counter.reset()
        self.count_changed.emit(self.counter.count, self.counter.state, "已重置")

    def stop(self) -> None:
        self._running = False
        self.wait(2000)

    def run(self) -> None:
        self._running = True

        try:
            if self.detector is None:
                self.detector = YOLOPoseDetector()
        except Exception as exc:
            self.error_occurred.emit(f"YOLO 模型加载失败：{exc}")
            self._running = False
            return

        # CAP_DSHOW 在 Windows 上通常能减少摄像头打开延迟。
        capture = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not capture.isOpened():
            self.error_occurred.emit("摄像头打开失败，请检查摄像头权限或设备编号")
            self._running = False
            return

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        capture.set(cv2.CAP_PROP_FPS, self.target_fps)

        # CPU 推理较慢，限制目标帧率可以降低占用并让界面更稳定。
        min_frame_time = 1.0 / max(self.target_fps, 1)
        while self._running:
            started_at = time.perf_counter()
            ok, frame = capture.read()
            if not ok:
                self.error_occurred.emit("读取摄像头画面失败")
                break

            # 每帧流程：姿态检测 -> 动作计数 -> 绘制结果 -> 发送给界面。
            pose_result = self.detector.detect(frame)
            if pose_result is None or pose_result.keypoints.size == 0:
                display_frame = draw_status_panel(frame, self.counter.count, self.counter.state, "未检测到人体")
                self.count_changed.emit(self.counter.count, self.counter.state, "未检测到人体")
            else:
                snapshot = self.counter.update(pose_result.keypoints, pose_result.confidence)
                display_frame = draw_status_panel(
                    pose_result.annotated_frame,
                    snapshot.count,
                    snapshot.state,
                    snapshot.message,
                )
                self.count_changed.emit(snapshot.count, snapshot.state, snapshot.message)

            self.frame_ready.emit(cv_frame_to_qimage(display_frame))

            elapsed = time.perf_counter() - started_at
            sleep_time = min_frame_time - elapsed
            if sleep_time > 0:
                self.msleep(int(sleep_time * 1000))

        capture.release()
        self._running = False
