from __future__ import annotations

import cv2
import numpy as np
from PyQt5.QtGui import QImage


def cv_frame_to_qimage(frame: np.ndarray) -> QImage:
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    height, width, channel = rgb_frame.shape
    bytes_per_line = channel * width
    image = QImage(rgb_frame.data, width, height, bytes_per_line, QImage.Format_RGB888)
    return image.copy()


def draw_status_panel(frame: np.ndarray, count: int, state: str, message: str) -> np.ndarray:
    output = frame.copy()
    display_message = {
        "请面对摄像头，确保全身入镜": "Full body required",
        "人体距离过远或关键点不稳定": "Move closer",
        "张开": "Open",
        "完成一次": "Rep completed",
        "准备张开": "Ready",
        "收回合拢": "Close",
        "未检测到人体": "No person",
        "已重置": "Reset",
    }.get(message, message)
    cv2.rectangle(output, (12, 12), (330, 112), (20, 20, 20), -1)
    cv2.putText(output, f"Count: {count}", (28, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 180), 2)
    cv2.putText(output, f"State: {state}", (28, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    cv2.putText(output, display_message, (28, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
    return output
