from __future__ import annotations

from dataclasses import dataclass

import numpy as np


NOSE = 0
# YOLOv8 pose 使用 COCO 17 点格式，下列索引用于开合跳动作判断。
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_ANKLE = 15
RIGHT_ANKLE = 16


@dataclass
class CounterSnapshot:
    """计数器每次更新后返回给界面的状态快照。"""

    count: int
    state: str
    message: str


class JumpingJackCounter:
    """基于人体关键点的开合跳计数器。"""

    def __init__(
        self,
        min_keypoint_confidence: float = 0.35,
        open_leg_ratio: float = 1.55,
        closed_leg_ratio: float = 1.25,
        arm_raise_margin: float = 18.0,
    ) -> None:
        self.min_keypoint_confidence = min_keypoint_confidence
        # 脚踝距离 / 肩宽，用相对比例减少人与摄像头距离变化造成的影响。
        self.open_leg_ratio = open_leg_ratio
        self.closed_leg_ratio = closed_leg_ratio
        # 手腕需要高过肩膀一定像素，避免轻微抬手造成误判。
        self.arm_raise_margin = arm_raise_margin
        self.count = 0
        # 状态机：CLOSED -> OPEN -> CLOSED 才计为完整一次。
        self.state = "CLOSED"

    def reset(self) -> None:
        self.count = 0
        self.state = "CLOSED"

    def update(self, keypoints: np.ndarray, confidence: np.ndarray) -> CounterSnapshot:
        # 关键点置信度太低时不更新计数，避免人体未完整入镜时误计。
        if not self._has_required_points(confidence):
            return CounterSnapshot(self.count, self.state, "请面对摄像头，确保全身入镜")

        shoulder_width = self._distance(keypoints[LEFT_SHOULDER], keypoints[RIGHT_SHOULDER])
        if shoulder_width < 20:
            return CounterSnapshot(self.count, self.state, "人体距离过远或关键点不稳定")

        ankle_distance = self._distance(keypoints[LEFT_ANKLE], keypoints[RIGHT_ANKLE])
        # 图像坐标系 y 越小越靠上，所以手腕 y 小于肩膀 y 表示手举起。
        left_arm_up = keypoints[LEFT_WRIST][1] < keypoints[LEFT_SHOULDER][1] - self.arm_raise_margin
        right_arm_up = keypoints[RIGHT_WRIST][1] < keypoints[RIGHT_SHOULDER][1] - self.arm_raise_margin
        arms_up = left_arm_up and right_arm_up

        leg_ratio = ankle_distance / shoulder_width
        legs_open = leg_ratio >= self.open_leg_ratio
        legs_closed = leg_ratio <= self.closed_leg_ratio

        # 合拢状态下检测到“手举起 + 腿张开”，进入 OPEN 状态，但暂不计数。
        if self.state == "CLOSED" and arms_up and legs_open:
            self.state = "OPEN"
            return CounterSnapshot(self.count, self.state, "张开")

        # 只有从 OPEN 回到合拢姿态，才认为完成了一次开合跳。
        if self.state == "OPEN" and not arms_up and legs_closed:
            self.state = "CLOSED"
            self.count += 1
            return CounterSnapshot(self.count, self.state, "完成一次")

        message = "准备张开" if self.state == "CLOSED" else "收回合拢"
        return CounterSnapshot(self.count, self.state, message)

    def _has_required_points(self, confidence: np.ndarray) -> bool:
        # 开合跳只依赖肩、腕、踝几个关键点，其他点缺失不影响计数。
        required = [
            LEFT_SHOULDER,
            RIGHT_SHOULDER,
            LEFT_WRIST,
            RIGHT_WRIST,
            LEFT_ANKLE,
            RIGHT_ANKLE,
        ]
        if confidence.shape[0] <= max(required):
            return False
        return all(confidence[index] >= self.min_keypoint_confidence for index in required)

    @staticmethod
    def _distance(point_a: np.ndarray, point_b: np.ndarray) -> float:
        return float(np.linalg.norm(point_a - point_b))
